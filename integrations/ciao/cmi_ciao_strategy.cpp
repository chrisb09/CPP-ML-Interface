/*
 * CPP-ML-Interface CIAO strategy shim (see cmi_ciao_strategy.h).
 *
 * Implements the FMI-compatible inference backend on top of the CMI
 * providers: one 5-D channels-last tensor in, one out, double <-> float32
 * conversion, and MPMD lifecycle handling for the PhyDLL strategy.
 */

#include "cmi_ciao_strategy.h"

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <mpi.h>

#include "data/ml_coupling_data.hpp"
#include "library/ml_coupling_library.hpp"
#include "provider/ml_coupling_provider_aixelerator.hpp"
#include "provider/ml_coupling_provider_phydll.hpp"
#include "provider/ml_coupling_provider_smartsim.hpp"

namespace {

thread_local std::string g_last_error;

void set_error(const std::string &msg)
{
    g_last_error = msg;
    std::cerr << "[CMI:CIAO] ERROR: " << msg << std::endl;
}

int64_t product(const int64_t *shape, int n)
{
    int64_t total = 1;
    for (int i = 0; i < n; ++i)
    {
        total *= shape[i];
    }
    return total;
}

bool is_phydll_strategy(int id)
{
    return id == 2 || id == 5;
}

bool is_aix_strategy(int id)
{
    return id == 1 || id == 3;
}

std::string env_or(const char *name, const std::string &fallback)
{
    const char *value = std::getenv(name);
    return (value != nullptr && *value != '\0') ? std::string(value) : fallback;
}

int env_int(const char *name, int fallback)
{
    const char *value = std::getenv(name);
    if (value == nullptr || *value == '\0')
    {
        return fallback;
    }
    return std::atoi(value);
}

// The handle owns: the CMI provider, the borrowed data containers that wrap
// the shim's float32 staging buffers, and the shape bookkeeping. Providers
// borrow the container pointers, so the containers must outlive the
// provider's last inference; the member order below guarantees destruction
// of the provider before the staging vectors shrink.
struct CmiCiaoHandle
{
    int strategy_id = 0;
    std::vector<int> input_dims;   // {b, x, y, z, c}
    std::vector<int> output_dims;  // {b, x, y, z, c}
    int64_t input_numel = 0;
    int64_t output_numel = 0;
    std::vector<float> input_buffer;   // float32 image of input_fields_pre
    std::vector<float> output_buffer; // float32 image of output_fields_post
    MLCouplingData<float> input_data;
    MLCouplingData<float> output_data;
    std::unique_ptr<MLCouplingLibrary<float, float>> library;
};

} // namespace

extern "C" void *cmi_ciao_create(int strategy_id,
                                 const char *model_path,
                                 const int64_t *input_shape,
                                 const int64_t *output_shape,
                                 int batch_size,
                                 int app_comm)
{
    if (model_path == nullptr || input_shape == nullptr || output_shape == nullptr)
    {
        set_error("cmi_ciao_create: null argument");
        return nullptr;
    }

    std::unique_ptr<CmiCiaoHandle> handle(new (std::nothrow) CmiCiaoHandle());
    if (!handle)
    {
        set_error("cmi_ciao_create: out of memory");
        return nullptr;
    }
    handle->strategy_id = strategy_id;

    for (int i = 0; i < 5; ++i)
    {
        handle->input_dims.push_back(static_cast<int>(input_shape[i]));
        handle->output_dims.push_back(static_cast<int>(output_shape[i]));
    }
    handle->input_numel = product(input_shape, 5);
    handle->output_numel = product(output_shape, 5);
    if (handle->input_numel <= 0 || handle->output_numel <= 0)
    {
        set_error("cmi_ciao_create: non-positive tensor size");
        return nullptr;
    }
    handle->input_buffer.assign(static_cast<size_t>(handle->input_numel), 0.0f);
    handle->output_buffer.assign(static_cast<size_t>(handle->output_numel), 0.0f);
    handle->input_data.add_tensor(
        MLCouplingTensor<float>::wrap_flat(handle->input_buffer.data(), handle->input_dims));
    handle->output_data.add_tensor(
        MLCouplingTensor<float>::wrap_flat(handle->output_buffer.data(), handle->output_dims));

    try
    {
        if (is_aix_strategy(strategy_id))
        {
#ifdef WITH_AIX
            MPI_Comm comm = (app_comm == 0) ? MPI_COMM_WORLD : MPI_Comm_f2c(app_comm);
            handle->library = std::make_unique<MLCouplingLibraryAixelerator<float, float>>(
                std::string(model_path),
                batch_size > 0 ? batch_size : 1,
                comm,
                /*enable_hybrid=*/false,
                /*host_fraction=*/std::nullopt,
                &handle->input_data,
                &handle->output_data,
                env_or("CMI_CIAO_AIX_COMMUNICATION_MODE", "collective"));
#else
            (void)app_comm;
            (void)batch_size;
            set_error("cmi_ciao_create: AIx strategy requested but CMI was built without WITH_AIX");
            return nullptr;
#endif
        }
        else if (strategy_id == 4)
        {
#ifdef WITH_SMARTSIM
            // TF SavedModel serving in RedisAI requires the graph's
            // input/output tensor names; pass them as comma-separated env.
            auto split_labels = [](const char *env, char delim = ',')
            {
                std::vector<std::string> out;
                if (env != nullptr && *env != '\0')
                {
                    std::string s(env), item;
                    std::stringstream ss(s);
                    while (std::getline(ss, item, delim))
                    {
                        if (!item.empty())
                        {
                            out.push_back(item);
                        }
                    }
                }
                return out;
            };
            // app_comm is a Fortran MPI_Fint; 0 means "unset -> world", the
            // same convention as the AIx branch above. The per-GPU upload
            // chains (SMARTSIM_MPI_PUT_CHAINS_PER_GPU) need a real solver
            // communicator, so resolve it here instead of passing a raw 0.
            const int upload_comm = (app_comm == 0) ? MPI_Comm_c2f(MPI_COMM_WORLD) : app_comm;
            handle->library = std::make_unique<MLCouplingLibrarySmartsim<float, float>>(
                /*device=*/env_or("CMI_CIAO_SMARTSIM_DEVICE", "GPU"),
                /*model_backend=*/env_or("CMI_CIAO_SMARTSIM_MODEL_BACKEND", "TORCH"),
                std::string(model_path),
                /*model_name=*/env_or("CMI_CIAO_SMARTSIM_MODEL_NAME", "ciao_model"),
                /*host=*/env_or("CMI_CIAO_SMARTSIM_HOST", ""),
                /*port=*/env_int("CMI_CIAO_SMARTSIM_PORT", -1),
                /*nodes=*/env_int("CMI_CIAO_SMARTSIM_NODES", -1),
                /*num_gpus=*/-1,
                /*first_gpu=*/0,
                /*batch_size=*/env_int("CMI_CIAO_SMARTSIM_BATCH_SIZE", 0),
                /*min_batch_size=*/env_int("CMI_CIAO_SMARTSIM_MIN_BATCH_SIZE", 0),
                /*min_batch_timeout=*/env_int("CMI_CIAO_SMARTSIM_MIN_BATCH_TIMEOUT", 0),
                /*command_timeout=*/-1,
                /*socket_timeout=*/-1,
                /*model_timeout=*/-1,
                /*tf_input_labels=*/split_labels(std::getenv("CMI_CIAO_SMARTSIM_TF_INPUT_LABELS")),
                /*tf_output_labels=*/split_labels(std::getenv("CMI_CIAO_SMARTSIM_TF_OUTPUT_LABELS")),
                /*tf_input_keys=*/std::vector<std::string>(),
                &handle->input_data,
                &handle->output_data,
                /*db_layout=*/env_or("CMI_CIAO_SMARTSIM_DB_LAYOUT", "shared"),
                /*upload_chain_comm_f=*/upload_comm);
#else
            (void)app_comm;
            set_error("cmi_ciao_create: SmartSim strategy requested but CMI was built without WITH_SMARTSIM");
            return nullptr;
#endif
        }
        else if (is_phydll_strategy(strategy_id))
        {
#ifdef WITH_PHYDLL
            // The MPMD world split was performed by cmi_ciao_mpmd_init;
            // the provider must treat PhyDLL as externally initialized.
            setenv("CMI_PHYDLL_ASSUME_INITIALIZED", "1", 1);
            handle->library = std::make_unique<MLCouplingLibraryPhydll<float, float>>(
                std::string(model_path),
                /*backend=*/env_or("CMI_CIAO_PHYDLL_BACKEND", "TORCH"),
                /*device=*/env_or("CMI_CIAO_PHYDLL_DEVICE", "GPU"),
                /*batch_size=*/env_int("CMI_CIAO_PHYDLL_BATCH_SIZE", 0),
                /*transport_layout=*/env_or("CMI_CIAO_PHYDLL_TRANSPORT_LAYOUT", "auto"),
                &handle->input_data,
                &handle->output_data,
                /*solver_readiness_wait=*/env_int("CMI_CIAO_PHYDLL_READINESS_WAIT", 0) != 0);
#else
            set_error("cmi_ciao_create: PhyDLL strategy requested but CMI was built without WITH_PHYDLL");
            return nullptr;
#endif
        }
        else
        {
            set_error("cmi_ciao_create: unknown strategy id " + std::to_string(strategy_id));
            return nullptr;
        }
    }
    catch (const std::exception &e)
    {
        set_error(std::string("cmi_ciao_create: ") + e.what());
        return nullptr;
    }

    if (!handle->library)
    {
        set_error("cmi_ciao_create: provider construction failed");
        return nullptr;
    }

    g_last_error.clear();
    return handle.release();
}

extern "C" int cmi_ciao_inference(void *raw,
                                  const double *input_fields_pre,
                                  double *output_fields_post)
{
    if (raw == nullptr || input_fields_pre == nullptr || output_fields_post == nullptr)
    {
        set_error("cmi_ciao_inference: null argument");
        return 1;
    }
    CmiCiaoHandle *handle = static_cast<CmiCiaoHandle *>(raw);

    // double -> float32. A Fortran (b,x,y,z,c) column-major array and a C
    // row-major [b][x][y][z][c] array share the same element order, so the
    // conversion is a flat copy.
    const size_t in_n = static_cast<size_t>(handle->input_numel);
    for (size_t i = 0; i < in_n; ++i)
    {
        handle->input_buffer[i] = static_cast<float>(input_fields_pre[i]);
    }

    try
    {
        handle->library->static_inference(&handle->input_data, &handle->output_data);
    }
    catch (const std::exception &e)
    {
        set_error(std::string("cmi_ciao_inference: ") + e.what());
        return 2;
    }

    // float32 -> double
    const size_t out_n = static_cast<size_t>(handle->output_numel);
    for (size_t i = 0; i < out_n; ++i)
    {
        output_fields_post[i] = static_cast<double>(handle->output_buffer[i]);
    }
    return 0;
}

extern "C" void cmi_ciao_destroy(void *raw)
{
    if (raw == nullptr)
    {
        return;
    }
    CmiCiaoHandle *handle = static_cast<CmiCiaoHandle *>(raw);
    // The provider borrows the data containers; destroy it first (member
    // order already guarantees this, the reset is explicit for clarity).
    handle->library.reset();
    delete handle;
}

extern "C" int cmi_ciao_mpmd_init(int strategy_id, int global_comm, int *local_comm)
{
    if (local_comm == nullptr)
    {
        set_error("cmi_ciao_mpmd_init: null local_comm");
        return 1;
    }

    if (is_phydll_strategy(strategy_id))
    {
#ifdef WITH_PHYDLL
        // MPMD split protocol (see cmi/dl_clients/dl_client.cpp and
        // test/phydll_mpmd): the DL client opens with
        // MPI_Comm_split(WORLD, MPI_UNDEFINED) to opt out of the solver
        // communicator. The solver MUST match that split with color 0
        // BEFORE phydll_init, because phydll_init performs its own world
        // split (the PHY/DL communicators) that the client joins as its
        // second split. Skipping the first round makes the client's kernel
        // split wait forever, deadlocking the later field-definition
        // bcasts rooted at the DL side.
        int world_rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        MPI_Comm app_comm = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, 0, world_rank, &app_comm);
        // app_comm has the same membership as the PhyDLL local comm that
        // phydll_init returns below; keep the PhyDLL one.
        if (app_comm != MPI_COMM_NULL)
        {
            MPI_Comm_free(&app_comm);
        }

        // Collective on MPI_COMM_WORLD: the solver ranks call this from
        // parallel_init; the DL client ranks perform their side through
        // their own PhyDLL init. After the split, the solver works on the
        // returned local communicator.
        char mode[] = "physical";
        phydll_init(mode);
        MPI_Comm local = phydll_get_local_mpi_comm();
        *local_comm = MPI_Comm_c2f(local);
        // The CMI PhyDLL provider constructed later must not re-initialize.
        setenv("CMI_PHYDLL_ASSUME_INITIALIZED", "1", 1);
        return 0;
#else
        (void)global_comm;
        set_error("cmi_ciao_mpmd_init: PhyDLL strategy requested but CMI was built without WITH_PHYDLL");
        return 2;
#endif
    }

    // AIx / SmartSim run SPMD inside the solver allocation: no split.
    *local_comm = global_comm;
    return 0;
}

extern "C" int cmi_ciao_mpmd_finalize(int strategy_id)
{
    if (is_phydll_strategy(strategy_id))
    {
#ifdef WITH_PHYDLL
        phydll_finalize();
        unsetenv("CMI_PHYDLL_ASSUME_INITIALIZED");
#endif
    }
    return 0;
}

extern "C" const char *cmi_ciao_last_error(void)
{
    return g_last_error.c_str();
}
