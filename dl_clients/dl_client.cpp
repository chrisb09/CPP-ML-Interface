#include <iostream>
#include <cstring>
#include <string>
#include <vector>
#include <cerrno>
#include <cstdlib>

#include <mpi.h>

#include "phydll_dl_runtime.hpp"
#ifdef FORWARD_CPU_DIAGNOSTIC
#include "forward_cpu_diagnostic.hpp"
#include <ATen/Parallel.h>
#endif

#ifdef PHYDLL_DL_USE_TORCH
#include <torch/script.h>
#include <torch/torch.h>
#if __has_include(<c10/cuda/CUDAStream.h>) && __has_include(<c10/cuda/impl/cuda_cmake_macros.h>)
#include <c10/cuda/CUDAStream.h>
#define PHYDLL_HAS_CUDA_STREAM 1
#endif
#endif

#ifdef PHYDLL_DL_USE_TENSORFLOW
// TF C API path (mirrors the AIxeleratorService tensorflowInference strategy
// and the import-time device pinning validated in the RedisAI fix): the
// client loads a frozen GraphDef, pins it to its GPU at import time and
// runs TF_SessionRun per frame. The physics wire format is double; the
// graph is executed in float32 with conversions at the client boundary.
extern "C" {
#include "tensorflow/c/c_api.h"
}
#include <fstream>
#include <sstream>
#endif

#ifdef USE_SCOREP
#if __has_include(<scorep/SCOREP_User.h>)
#include <scorep/SCOREP_User.h>
#elif __has_include(<SCOREP_User.h>)
#include <SCOREP_User.h>
#endif
SCOREP_USER_REGION_DEFINE(handle_dl_input_unpack);
SCOREP_USER_REGION_DEFINE(handle_dl_output_allocate);
SCOREP_USER_REGION_DEFINE(handle_dl_input_allocate);
SCOREP_USER_REGION_DEFINE(handle_dl_h2d);
SCOREP_USER_REGION_DEFINE(handle_dl_torch_forward);
SCOREP_USER_REGION_DEFINE(handle_dl_d2h);
SCOREP_USER_REGION_DEFINE(handle_dl_output_reorder);
SCOREP_USER_REGION_DEFINE(handle_dl_send_output);
SCOREP_USER_REGION_DEFINE(handle_dl_inference_steady);
#endif

namespace {
int get_env_int(const char *name, int fallback) {
    const char *value = std::getenv(name);
    if (!value || value[0] == '\0') {
        return fallback;
    }
    return std::atoi(value);
}

struct BcastMetaHeader
{
    int32_t magic = 0;
    int32_t version = 0;
    int32_t model_len = 0;
    int32_t backend_len = 0;
    int32_t device_len = 0;
    int32_t batch_size = 0;
    int32_t num_inputs = 0;
    int32_t num_outputs = 0;
    int64_t total_input = 0;
    int64_t total_output = 0;
    int32_t dtype = 0;
    int32_t layout = 0;
    int32_t num_input_dims = 0;
    int32_t num_output_dims = 0;
    int32_t layout_kind = 0;   // 0 = packed, 1 = uniform_chunks
    int32_t phy_count = 0;     // fields sent by the source PHY rank
    int32_t dl_count = 0;      // fields the source PHY rank expects back
    int32_t solver_readiness_wait = 0;
    int64_t field_size = 0;    // per-field per-source size in doubles
};
static_assert(sizeof(BcastMetaHeader) == 88, "Metadata wire header must be 88 bytes");
static_assert(offsetof(BcastMetaHeader, solver_readiness_wait) == 76, "Readiness flag wire offset must be 76");

struct BcastMeta
{
    bool valid = false;
    std::string model_path;
    std::string backend;
    std::string device;
    int batch_size = 0;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<std::vector<int64_t>> output_shapes;
    int64_t total_input = 0;
    int64_t total_output = 0;
    int64_t field_size = 0;
    int layout_kind = 0;
    int phy_count = 0;
    int dl_count = 0;
    bool solver_readiness_wait = false;
};

BcastMeta receive_p2p_metadata(int source_rank)
{
    constexpr int kBcastMetaMagic = 0x4D4C434D; // "MLCM"
    constexpr int kBcastMetaVersion = 4;

    BcastMetaHeader header;
    MPI_Status status;
    std::fprintf(stderr, "[PHYDLL:DL] MPI_Recv header from source_rank=%d\n", source_rank); std::fflush(stderr);
    MPI_Recv(&header, sizeof(header), MPI_BYTE, source_rank, source_rank, MPI_COMM_WORLD, &status);
    std::fprintf(stderr, "[PHYDLL:DL] MPI_Recv header from source_rank=%d DONE (magic=%x)\n", source_rank, header.magic); std::fflush(stderr);

    if (header.magic != kBcastMetaMagic || header.version != kBcastMetaVersion)
    {
        return {};
    }
    if (header.solver_readiness_wait != 0 && header.solver_readiness_wait != 1) {
        std::fprintf(stderr, "[PHYDLL:DL] ERROR: invalid solver_readiness_wait flag\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const size_t payload_size = static_cast<size_t>(header.model_len + header.backend_len + header.device_len) +
                                (static_cast<size_t>(header.num_input_dims + header.num_output_dims) * sizeof(int64_t));
    std::fprintf(stderr, "[PHYDLL:DL] Allocating payload size %zu\n", payload_size); std::fflush(stderr);
    std::vector<unsigned char> payload(payload_size);
    if (payload_size > 0)
    {
        std::fprintf(stderr, "[PHYDLL:DL] MPI_Recv payload from source_rank=%d\n", source_rank); std::fflush(stderr);
        MPI_Recv(payload.data(), static_cast<int>(payload.size()), MPI_BYTE, source_rank, source_rank, MPI_COMM_WORLD, &status);
        std::fprintf(stderr, "[PHYDLL:DL] MPI_Recv payload from source_rank=%d DONE\n", source_rank); std::fflush(stderr);
    }

    BcastMeta meta;
    meta.valid = true;
    meta.total_input = header.total_input;
    meta.total_output = header.total_output;
    meta.batch_size = header.batch_size;
    meta.field_size = header.field_size;
    meta.layout_kind = header.layout_kind;
    meta.phy_count = header.phy_count;
    meta.dl_count = header.dl_count;
    meta.solver_readiness_wait = header.solver_readiness_wait != 0;

    size_t offset = 0;
    if (header.model_len > 0)
    {
        meta.model_path.assign(reinterpret_cast<const char *>(payload.data() + offset), header.model_len);
        offset += static_cast<size_t>(header.model_len);
    }
    if (header.backend_len > 0)
    {
        meta.backend.assign(reinterpret_cast<const char *>(payload.data() + offset), header.backend_len);
        offset += static_cast<size_t>(header.backend_len);
    }
    if (header.device_len > 0)
    {
        meta.device.assign(reinterpret_cast<const char *>(payload.data() + offset), header.device_len);
        offset += static_cast<size_t>(header.device_len);
    }

    if (header.num_input_dims > 0)
    {
        std::vector<int64_t> flat_in_dims(header.num_input_dims);
        std::memcpy(flat_in_dims.data(), payload.data() + offset, header.num_input_dims * sizeof(int64_t));
        offset += static_cast<size_t>(header.num_input_dims) * sizeof(int64_t);

        size_t d_idx = 0;
        for (int i = 0; i < header.num_inputs && d_idx < flat_in_dims.size(); ++i) {
            int64_t ndim = flat_in_dims[d_idx++];
            std::vector<int64_t> shape;
            for (int64_t d = 0; d < ndim && d_idx < flat_in_dims.size(); ++d) {
                shape.push_back(flat_in_dims[d_idx++]);
            }
            meta.input_shapes.push_back(shape);
        }
    }
    if (header.num_output_dims > 0)
    {
        std::vector<int64_t> flat_out_dims(header.num_output_dims);
        std::memcpy(flat_out_dims.data(), payload.data() + offset, header.num_output_dims * sizeof(int64_t));
        
        size_t d_idx = 0;
        for (int i = 0; i < header.num_outputs && d_idx < flat_out_dims.size(); ++i) {
            int64_t ndim = flat_out_dims[d_idx++];
            std::vector<int64_t> shape;
            for (int64_t d = 0; d < ndim && d_idx < flat_out_dims.size(); ++d) {
                shape.push_back(flat_out_dims[d_idx++]);
            }
            meta.output_shapes.push_back(shape);
        }
    }

    return meta;
}
} // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    // Exclude this DL rank from solver-only collectives. PhyDLL subsequently performs
    // its own split on MPI_COMM_WORLD for the physics/DL communicators.
    const int color = MPI_UNDEFINED;
    MPI_Comm local_comm = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, color, 0, &local_comm);

    int local_dl_rank = 0;

    const int dl_count = get_env_int("PHYDLL_DL_FIELD_COUNT", get_env_int("PHYDLL_DL_COUNT", 1));
    const char* warmup_env = std::getenv("CMI_SCOREP_WARMUP_CALLS");
    std::uint64_t profile_warmup_calls = 1;
    if (warmup_env != nullptr) {
        char* end = nullptr;
        errno = 0;
        const long calls = std::strtol(warmup_env, &end, 10);
        if (errno == ERANGE || end == warmup_env || *end != '\0' || calls < 0) {
            std::fprintf(stderr, "[PHYDLL:DL] ERROR: CMI_SCOREP_WARMUP_CALLS must be a nonnegative integer\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
            return 1;
        }
        profile_warmup_calls = static_cast<std::uint64_t>(calls);
    }

#ifdef PHYDLL_DL_USE_TORCH
    const int intra_threads = get_env_int("MLCOUPLING_INTRA_OP_THREADS", get_env_int("SLURM_CPUS_PER_TASK", 4));
    const int inter_threads = get_env_int("MLCOUPLING_INTER_OP_THREADS", 1);

    if (intra_threads > 0) {
        torch::set_num_threads(intra_threads);
    }
    if (inter_threads > 0) {
        torch::set_num_interop_threads(inter_threads);
    }
#endif

    std::fprintf(stderr, "[PHYDLL:DL] client started argv0=%s dl_count=%d torch=%s\n",
                 (argv && argv[0]) ? argv[0] : "(null)",
                 dl_count,
#ifdef PHYDLL_DL_USE_TORCH
                 "on"
#else
                 "off"
#endif
    );
#ifdef PHYDLL_DL_USE_TORCH
    if (intra_threads > 0 || inter_threads > 0) {
        std::fprintf(stderr, "[PHYDLL:DL] torch threads: intra=%d, inter=%d\n", 
                     (int)torch::get_num_threads(), (int)torch::get_num_interop_threads());
    }
#endif
    std::fflush(stderr);

    bool meta_initialized = false;
    bool model_loaded = false;
    std::string model_path;
    int64_t total_input_size = 0;
    int64_t total_output_size = 0;
    std::string device_name;
    BcastMeta final_meta;

#ifdef PHYDLL_DL_USE_TORCH
    torch::jit::script::Module model;
    torch::Device torch_device(torch::kCPU);
#endif
#ifdef PHYDLL_DL_USE_TENSORFLOW
    bool use_tf = false;
    TF_Graph *tf_graph = nullptr;
    TF_Session *tf_session = nullptr;
    TF_Output tf_input_op = {nullptr, 0};
    TF_Output tf_output_op = {nullptr, 0};
    int tf_gpu_id = -1;
#endif

    phydll_dl::DlRuntime runtime(dl_count);
    runtime.initialize();

    std::fprintf(stderr, "[PHYDLL:DL] getting ndest\n"); std::fflush(stderr);
    int ndest = phydll_get_ndest();
    int *dests = phydll_get_dest();
    std::fprintf(stderr, "[PHYDLL:DL] ndest=%d, dests=%p\n", ndest, (void*)dests); std::fflush(stderr);
    std::vector<long long> rank_batch_sizes(ndest, 1);
    std::vector<long long> rank_field_sizes(ndest, 0);
    std::vector<long long> rank_total_input(ndest, 0);
    std::vector<long long> rank_total_output(ndest, 0);
    std::vector<int> rank_layout_kind(ndest, 0);
    std::vector<int> rank_phy_count(ndest, 0);
    std::vector<std::vector<int64_t>> rank_input_shapes(ndest);
    for (int i = 0; i < ndest; ++i)
    {
        int source_rank = dests[i];
        std::fprintf(stderr, "[PHYDLL:DL] receiving metadata from dests[%d] = %d\n", i, source_rank); std::fflush(stderr);
        const auto p2p_meta = receive_p2p_metadata(source_rank);
        if (!p2p_meta.valid || (meta_initialized &&
            p2p_meta.solver_readiness_wait != final_meta.solver_readiness_wait)) {
            std::fprintf(stderr, "[PHYDLL:DL] ERROR: invalid metadata or mixed solver_readiness_wait flags across coupled ranks\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (p2p_meta.valid)
        {
            if (!meta_initialized)
            {
                model_path = p2p_meta.model_path;
                device_name = p2p_meta.device;
                final_meta = p2p_meta;
                meta_initialized = true;
            }
            total_input_size += p2p_meta.total_input;
            total_output_size += p2p_meta.total_output;
            if (!p2p_meta.input_shapes.empty() && !p2p_meta.input_shapes.front().empty()) {
                rank_batch_sizes[i] = p2p_meta.input_shapes.front().front();
            }
            rank_field_sizes[i] = p2p_meta.field_size;
            rank_total_input[i] = p2p_meta.total_input;
            rank_total_output[i] = p2p_meta.total_output;
            rank_layout_kind[i] = p2p_meta.layout_kind;
            if (!p2p_meta.input_shapes.empty()) {
                rank_input_shapes[i] = p2p_meta.input_shapes.front();
            }
            rank_phy_count[i] = p2p_meta.phy_count;
        }
    }
    std::fprintf(stderr, "[PHYDLL:DL] Finished receiving metadata from all %d sources\n", ndest); std::fflush(stderr);
    runtime.set_solver_readiness_wait(final_meta.solver_readiness_wait);

    const bool uniform_chunks = rank_layout_kind[0] == 1;
    for (int i = 0; i < ndest; ++i)
    {
        if (rank_layout_kind[i] != rank_layout_kind[0])
        {
            std::fprintf(stderr, "[PHYDLL:DL] ERROR: mixed transport layouts across coupled ranks (rank %d: %d, rank 0: %d).\n",
                         i, rank_layout_kind[i], rank_layout_kind[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (uniform_chunks && rank_phy_count[i] != rank_phy_count[0])
        {
            std::fprintf(stderr, "[PHYDLL:DL] ERROR: uniform_chunks requires identical PHY field counts across ranks (rank %d: %d, rank 0: %d).\n",
                         i, rank_phy_count[i], rank_phy_count[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    if (uniform_chunks)
    {
        if (runtime.dl_count() != final_meta.dl_count)
        {
            std::fprintf(stderr,
                         "[PHYDLL:DL] ERROR: uniform_chunks provider expects dl_count=%d but the client was launched with PHYDLL_DL_FIELD_COUNT=%d.\n",
                         final_meta.dl_count, runtime.dl_count());
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (runtime.phy_count() != rank_phy_count[0])
        {
            std::fprintf(stderr,
                         "[PHYDLL:DL] ERROR: uniform_chunks PHY field count mismatch: PhyDLL reports %d, provider sent %d.\n",
                         runtime.phy_count(), rank_phy_count[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    std::uint64_t frame_id = 0;
    phydll_dl::Frame frame;
    std::vector<double> output;
    std::vector<float> input;
    std::vector<double> input64;
    bool input_is_double = false;
    while (runtime.is_running()) {
        const bool profile_details = frame_id >= profile_warmup_calls;
        if (warmup_env != nullptr) runtime.set_detailed_profile_enabled(profile_details);
#ifdef USE_SCOREP
        // is_running() consumes the control signal, including shutdown, before this region.
        const bool profile_steady = warmup_env != nullptr && profile_details;
        if (profile_steady) SCOREP_USER_REGION_BEGIN(handle_dl_inference_steady, "dl_inference_steady", SCOREP_USER_REGION_TYPE_COMMON);
#endif
#ifndef FORWARD_CPU_DIAGNOSTIC
        std::fprintf(stderr, "[PHYDLL:DL] Waiting for frame %llu\n", (unsigned long long)frame_id); std::fflush(stderr);
#endif
        runtime.receive_frame(frame);
#ifndef FORWARD_CPU_DIAGNOSTIC
        std::fprintf(stderr, "[PHYDLL:DL] Received frame %llu (has_meta=%d, data_size=%zu)\n", 
                     (unsigned long long)frame_id, frame.has_meta, frame.data.size()); 
        std::fflush(stderr);
#endif

        if (frame.has_meta && !meta_initialized && frame.meta.phase == phydll_dl::MetaPhase::Init) {
            model_path = frame.meta.entries.empty() ? std::string() : frame.meta.entries.front().model_path;
            device_name = frame.meta.entries.empty() ? std::string() : frame.meta.entries.front().device;
            total_input_size = 0;
            total_output_size = 0;
            // Note: frame.meta uses old flattened sizes. 
            // In a complete implementation we'd update frame.meta.entries parsing too, 
            // but forSTATIC api mode, total_input_size is already populated correctly via p2p_meta.
            rank_batch_sizes.resize(frame.meta.entries.size(), 1);
            for (size_t i = 0; i < frame.meta.entries.size(); ++i) {
                const auto& entry = frame.meta.entries[i];
                for (const auto size : entry.input_sizes) {
                    total_input_size += size;
                }
                for (const auto size : entry.output_sizes) {
                    total_output_size += size;
                }
                rank_batch_sizes[i] = 1;
            }
            meta_initialized = true;
        }

        if (meta_initialized && !model_loaded) {
#ifdef PHYDLL_DL_USE_TENSORFLOW
            use_tf = (final_meta.backend == "TF" || final_meta.backend == "tf");
            if (use_tf && model_path.empty()) {
                std::fprintf(stderr, "[PHYDLL:DL] ERROR: TF backend selected but no model path.\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            if (use_tf) {
                // Read the frozen GraphDef blob.
                std::ifstream graph_file(model_path, std::ios::binary);
                if (!graph_file) {
                    std::fprintf(stderr, "[PHYDLL:DL] ERROR: cannot open TF model file '%s'.\n",
                                 model_path.c_str());
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                std::ostringstream graph_stream;
                graph_stream << graph_file.rdbuf();
                const std::string graph_blob = graph_stream.str();

                const bool wants_gpu =
                    !device_name.empty() && device_name != "CPU" && device_name != "cpu";

                TF_Status *st = TF_NewStatus();
                tf_graph = TF_NewGraph();
                TF_ImportGraphDefOptions *import_opts = TF_NewImportGraphDefOptions();
                TF_SessionOptions *session_opts = TF_NewSessionOptions();

                if (wants_gpu) {
                    // GPU: allow_growth only. Per-GPU pinning is done via the
                    // import-time default device (TF's process-global
                    // virtual->physical GPU map forbids per-session
                    // visible_device_list; see the RedisAI fix).
                    static const uint8_t allow_growth[4] = {0x32, 0x02, 0x20, 0x01};
                    TF_SetConfig(session_opts, (const void *)allow_growth, 4, st);
                    if (TF_GetCode(st) != TF_OK) {
                        std::fprintf(stderr, "[PHYDLL:DL] ERROR: TF session config: %s\n", TF_Message(st));
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }

                    // Map this DL rank to a GPU (round-robin over the local
                    // DL ranks; env override PHYDLL_DL_GPU_ID).
                    MPI_Comm dl_comm = phydll_get_local_mpi_comm();
                    MPI_Comm local_dl_comm = MPI_COMM_NULL;
                    MPI_Comm_split_type(dl_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_dl_comm);
                    int local_dl_rank_tf = 0;
                    MPI_Comm_rank(local_dl_comm, &local_dl_rank_tf);
                    MPI_Comm_free(&local_dl_comm);

                    // Enumerate GPUs through a probe session. IMPORTANT:
                    // the probe must run on a throwaway graph — creating a
                    // session on the model graph would freeze its version,
                    // and TF_GraphImportGraphDef after that is illegal (the
                    // executor can hang on the first SessionRun).
                    TF_Status *probe_status = TF_NewStatus();
                    TF_Graph *probe_graph = TF_NewGraph();
                    TF_Session *probe = TF_NewSession(probe_graph, session_opts, probe_status);
                    int gpu_count = 0;
                    if (probe && TF_GetCode(probe_status) == TF_OK) {
                        TF_DeviceList *devices = TF_SessionListDevices(probe, probe_status);
                        const int n = TF_DeviceListCount(devices);
                        for (int i = 0; i < n; ++i) {
                            if (std::strcmp(TF_DeviceListType(devices, i, probe_status), "GPU") == 0) {
                                ++gpu_count;
                            }
                        }
                        TF_DeleteDeviceList(devices);
                    }
                    if (probe) {
                        TF_CloseSession(probe, probe_status);
                        TF_DeleteSession(probe, probe_status);
                    }
                    TF_DeleteGraph(probe_graph);
                    TF_DeleteStatus(probe_status);

                    if (gpu_count > 0) {
                        tf_gpu_id = local_dl_rank_tf % gpu_count;
                        tf_gpu_id = get_env_int("PHYDLL_DL_GPU_ID", tf_gpu_id);
                        char pin[32];
                        std::snprintf(pin, sizeof(pin), "/GPU:%d", tf_gpu_id);
                        TF_ImportGraphDefOptionsSetDefaultDevice(import_opts, pin);
                        std::cerr << "[PHYDLL:DL] TF client: local DL rank " << local_dl_rank_tf
                                  << " pinned to " << pin << " (" << gpu_count << " GPUs visible)"
                                  << std::endl;
                    } else {
                        std::cerr << "[PHYDLL:DL] TF client: GPU requested but none visible; "
                                     "continuing unpinned (CPU placement)" << std::endl;
                    }
                } else {
                    // CPU: config.device_count = {'GPU': 0}
                    static const uint8_t no_gpu[9] = {0x0a, 0x07, 0x0a, 0x03, 0x47,
                                                      0x50, 0x55, 0x10, 0x00};
                    TF_SetConfig(session_opts, (const void *)no_gpu, 9, st);
                    if (TF_GetCode(st) != TF_OK) {
                        std::fprintf(stderr, "[PHYDLL:DL] ERROR: TF session config: %s\n", TF_Message(st));
                        MPI_Abort(MPI_COMM_WORLD, 1);
                    }
                }

                TF_Buffer buffer;
                std::memset(&buffer, 0, sizeof(buffer));
                buffer.length = graph_blob.size();
                buffer.data = graph_blob.data();
                TF_GraphImportGraphDef(tf_graph, &buffer, import_opts, st);
                if (TF_GetCode(st) != TF_OK) {
                    std::fprintf(stderr, "[PHYDLL:DL] ERROR: TF graph import failed: %s\n", TF_Message(st));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }

                tf_session = TF_NewSession(tf_graph, session_opts, st);
                if (TF_GetCode(st) != TF_OK) {
                    std::fprintf(stderr, "[PHYDLL:DL] ERROR: TF session creation failed: %s\n", TF_Message(st));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }

                // Resolve input/output operations by label (op names, no
                // ":0" suffix), mirroring RedisAI's INPUTS/OUTPUTS contract.
                const char *input_label = std::getenv("PHYDLL_DL_TF_INPUT_LABELS");
                const char *output_label = std::getenv("PHYDLL_DL_TF_OUTPUT_LABELS");
                const std::string in_name = input_label ? input_label : "keras_tensor";
                const std::string out_name = output_label ? output_label : "Identity";
                tf_input_op.oper = TF_GraphOperationByName(tf_graph, in_name.c_str());
                tf_output_op.oper = TF_GraphOperationByName(tf_graph, out_name.c_str());
                if (tf_input_op.oper == nullptr || tf_output_op.oper == nullptr) {
                    std::fprintf(stderr,
                                 "[PHYDLL:DL] ERROR: TF graph has no op named '%s' (input) or '%s' "
                                 "(output). Set PHYDLL_DL_TF_{INPUT,OUTPUT}_LABELS.\n",
                                 in_name.c_str(), out_name.c_str());
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }

                TF_DeleteImportGraphDefOptions(import_opts);
                TF_DeleteSessionOptions(session_opts);
                TF_DeleteStatus(st);
                std::cerr << "[PHYDLL:DL] TF model loaded: " << model_path
                          << " (input '" << in_name << "', output '" << out_name << "')"
                          << std::endl;
            }
#endif
#ifdef PHYDLL_DL_USE_TORCH
            if (!use_tf) {
            const bool wants_gpu = !device_name.empty() && device_name != "CPU" && device_name != "cpu";
            if (wants_gpu) {
                // Query the communicator containing only the DL ranks (after initialization)
                MPI_Comm dl_comm = phydll_get_local_mpi_comm();
                MPI_Comm local_dl_comm = MPI_COMM_NULL;
                MPI_Comm_split_type(dl_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_dl_comm);
                MPI_Comm_rank(local_dl_comm, &local_dl_rank);
                MPI_Comm_free(&local_dl_comm);

                const bool cuda_ok = torch::cuda::is_available() && torch::cuda::device_count() > 0;
                if (cuda_ok) {
                    const int local_gpu_count = torch::cuda::device_count();
                    int gpu_id = local_dl_rank % local_gpu_count;
                    gpu_id = get_env_int("PHYDLL_DL_GPU_ID", gpu_id);
                    std::cerr << "[PHYDLL:DL] Using local DL rank " << local_dl_rank 
                              << " mapped to GPU device index: " << gpu_id << std::endl;
                    torch_device = torch::Device(torch::kCUDA, gpu_id);
                } else {
                    std::cerr << "[PHYDLL:DL] requested GPU but no CUDA device available; using CPU" << std::endl;
                    torch_device = torch::Device(torch::kCPU);
                }
            } else {
                torch_device = torch::Device(torch::kCPU);
            }

            if (!model_path.empty()) {
                try {
                    model = torch::jit::load(model_path);
                    model.eval();
                    model.to(torch_device);
                    // The physics solver packs double precision; the TorchScript
                    // model may expect either float32 or float64.  Match the
                    // model's own dtype (env override: PHYDLL_DL_DTYPE).
                    const char* dtype_env = std::getenv("PHYDLL_DL_DTYPE");
                    if (dtype_env && (std::strcmp(dtype_env, "float64") == 0 || std::strcmp(dtype_env, "double") == 0)) {
                        input_is_double = true;
                    } else if (dtype_env && (std::strcmp(dtype_env, "float32") == 0 || std::strcmp(dtype_env, "float") == 0)) {
                        input_is_double = false;
                    } else {
                        for (const auto& buf : model.buffers(/*recurse=*/true)) {
                            input_is_double = (buf.scalar_type() == torch::kFloat64);
                            break;
                        }
                    }
                    std::cerr << "[PHYDLL:DL] model loaded (input dtype "
                              << (input_is_double ? "float64" : "float32") << ")" << std::endl;
                } catch (const c10::Error &e) {
                    std::cerr << "Failed to load TorchScript model: " << e.what() << std::endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
            } // !use_tf
#else
            if (!model_path.empty()
#ifdef PHYDLL_DL_USE_TENSORFLOW
                && !use_tf
#endif
            ) {
                std::cerr << "Model path provided, but libtorch is not enabled." << std::endl;
            }
#endif

            std::fprintf(stderr, "[PHYDLL:DL] meta init model_path='%s' total_input=%lld total_output=%lld\n",
                         model_path.c_str(),
                         static_cast<long long>(total_input_size),
                         static_cast<long long>(total_output_size));
            std::fflush(stderr);
            model_loaded = true;
        }

        if (!meta_initialized) {
#ifdef USE_SCOREP
            if (profile_steady) SCOREP_USER_REGION_END(handle_dl_inference_steady);
#endif
            continue;
        }

#ifdef USE_SCOREP
        if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_output_allocate, "dl_output_allocate", SCOREP_USER_REGION_TYPE_COMMON);
#endif
        output.resize(static_cast<size_t>(runtime.field_size()) * static_cast<size_t>(runtime.dl_count()));
        // Packed transport padding and the no-model fallback must remain zero each frame.
        std::fill(output.begin(), output.end(), 0.0);
#ifdef USE_SCOREP
        if (profile_details) SCOREP_USER_REGION_END(handle_dl_output_allocate);
#endif
        bool used_model = false;

#ifdef PHYDLL_DL_USE_TORCH
        if (!model_path.empty() && !use_tf) {
            #ifdef USE_SCOREP
            if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_input_allocate, "dl_input_allocate", SCOREP_USER_REGION_TYPE_COMMON);
            #endif
            if (input_is_double) {
                input64.resize(static_cast<size_t>(total_input_size));
                std::fill(input64.begin(), input64.end(), 0.0);
            } else {
                input.resize(static_cast<size_t>(total_input_size));
                std::fill(input.begin(), input.end(), 0.0f);
            }
            auto store_input = [&](long long idx, double value) {
                if (input_is_double) {
                    input64[static_cast<size_t>(idx)] = value;
                } else {
                    input[static_cast<size_t>(idx)] = static_cast<float>(value);
                }
            };
            #ifdef USE_SCOREP
            if (profile_details) SCOREP_USER_REGION_END(handle_dl_input_allocate);
            #endif
            int ndest = phydll_get_ndest();
            long long batch_size = 0;
            for (int i = 0; i < ndest; ++i) {
                batch_size += rank_batch_sizes[i];
            }
            const long long field_size_per_rank = runtime.field_size() / std::max(1, ndest);
            const long long input_per_rank_used = static_cast<long long>(total_input_size) / batch_size;

#ifndef FORWARD_CPU_DIAGNOSTIC
            std::fprintf(stderr, "[PHYDLL:DL] Frame %llu extracting data: total_input_size=%lld, batch=%lld, field/rank=%lld, used/rank=%lld\n",
                         (unsigned long long)frame_id, (long long)total_input_size, batch_size, field_size_per_rank, input_per_rank_used);
            std::fflush(stderr);
#endif

            long long offset_so_far = 0;
            long long src_rank_start = 0;
            #ifdef USE_SCOREP
            if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_input_unpack, "dl_input_unpack", SCOREP_USER_REGION_TYPE_COMMON);
            #endif
            if (uniform_chunks) {
                // combined frame is field-major:
                //   field f = [rank0 chunk f][rank1 chunk f]...
                // with per-rank chunk sizes rank_field_sizes[i] and aggregated
                // field size runtime.field_size() = sum_i rank_field_sizes[i].
                const long long phy_count = rank_phy_count[0];
                const long long agg = runtime.field_size();
                std::vector<long long> agg_offsets(ndest + 1, 0);
                std::vector<long long> in_offsets(ndest + 1, 0);
                for (int i = 0; i < ndest; ++i) {
                    agg_offsets[i + 1] = agg_offsets[i] + rank_field_sizes[i];
                    in_offsets[i + 1] = in_offsets[i] + rank_total_input[i];
                }
                for (int i = 0; i < ndest; ++i) {
                    const long long g_r = rank_field_sizes[i];
                    for (long long f = 0; f < phy_count; ++f) {
                        const long long src_base = f * agg + agg_offsets[i];
                        const long long dst_base = in_offsets[i] + f * g_r;
                        for (long long b = 0; b < g_r; ++b) {
                            store_input(dst_base + b, frame.data[static_cast<size_t>(src_base + b)]);
                        }
                    }
                }
            } else {
                for (int i = 0; i < ndest; ++i) {
                    long long rank_batch = rank_batch_sizes[i];
                    for (long long s = 0; s < rank_batch; ++s) {
                        long long src_start = src_rank_start + s * input_per_rank_used;
                        long long dest_start = (offset_so_far + s) * input_per_rank_used;
                        for (long long j = 0; j < input_per_rank_used; ++j) {
                            store_input(dest_start + j, frame.data[src_start + j]);
                        }
                    }
                    offset_so_far += rank_batch;
                    src_rank_start += rank_field_sizes[i];
                }
            }
            #ifdef USE_SCOREP
            if (profile_details) SCOREP_USER_REGION_END(handle_dl_input_unpack);
            #endif

#ifndef FORWARD_CPU_DIAGNOSTIC
            std::fprintf(stderr, "[PHYDLL:DL] Frame %llu running inference\n", (unsigned long long)frame_id); std::fflush(stderr);
#endif

            auto options = torch::TensorOptions().dtype(input_is_double ? torch::kFloat64 : torch::kFloat32);
            std::vector<int64_t> actual_shape = {batch_size};
            if (!final_meta.input_shapes.empty()) {
                const auto& shape = final_meta.input_shapes.front();
                // It might include a batch dimension from the PHY side, which we replace with batch_size.
                // Assuming shape[0] is the batch dimension.
                if (shape.size() > 1) {
                    for (size_t d = 1; d < shape.size(); ++d) {
                        actual_shape.push_back(shape[d]);
                    }
                } else {
                    actual_shape.push_back(input_per_rank_used);
                }
            } else {
                actual_shape.push_back(input_per_rank_used);
            }

            #ifdef USE_SCOREP
            if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_h2d, "dl_h2d", SCOREP_USER_REGION_TYPE_COMMON);
            #endif
            // `input` is stable for the whole synchronous loop iteration, so the
            // borrowed from_blob view stays valid through forward(). `.to` is a
            // no-op on CPU and keeps this path correct on other devices.
            void* input_ptr = input_is_double
                ? static_cast<void*>(input64.data())
                : static_cast<void*>(input.data());
            auto input_tensor = torch::from_blob(input_ptr, {batch_size, input_per_rank_used}, options);
            input_tensor = input_tensor.view(actual_shape);
            input_tensor = input_tensor.to(torch_device);
            #ifdef PHYDLL_HAS_CUDA_STREAM
            if (torch_device.is_cuda()) {
                c10::cuda::getCurrentCUDAStream(torch_device.index()).synchronize();
            }
            #endif
            #ifdef USE_SCOREP
            if (profile_details) SCOREP_USER_REGION_END(handle_dl_h2d);
            #endif
            try {
                torch::NoGradGuard no_grad;
                long long max_chunk_size = final_meta.batch_size > 0 ? static_cast<long long>(final_meta.batch_size) : batch_size;
                std::vector<torch::Tensor> outputs;
                #ifdef USE_SCOREP
                if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_torch_forward, "dl_torch_forward", SCOREP_USER_REGION_TYPE_COMMON);
                #endif
                for (long long chunk_idx = 0; chunk_idx < batch_size; chunk_idx += max_chunk_size) {
                    long long chunk_size = std::min(max_chunk_size, batch_size - chunk_idx);
                    auto chunk_tensor = input_tensor.slice(0, chunk_idx, chunk_idx + chunk_size);
#ifdef FORWARD_CPU_DIAGNOSTIC
                    forward_cpu_diagnostic::metadata("phydll_forward", chunk_tensor, model,
                        at::get_num_threads(), at::get_num_interop_threads());
                    std::vector<torch::jit::IValue> forward_inputs = {chunk_tensor};
                    outputs.push_back(forward_cpu_diagnostic::forward("phydll_forward", [&] {
                        return model.forward(forward_inputs).toTensor();
                    }));
#else
                    outputs.push_back(model.forward({chunk_tensor}).toTensor());
#endif
                }
                // Assemble multi-chunk outputs directly into one contiguous slice
                // layout instead of torch::cat. Fall back to cat for scalar or
                // otherwise mismatched chunk shapes so semantics stay identical.
                auto trim_matches = [](const torch::Tensor& a, const torch::Tensor& b) {
                    if (a.dim() != b.dim()) return false;
                    for (int64_t d = 1; d < a.dim(); ++d) {
                        if (a.size(d) != b.size(d)) return false;
                    }
                    return true;
                };
                bool assemblable = !outputs.empty() && outputs.front().dim() > 0;
                for (const auto& chunk : outputs) {
                    if (chunk.dim() != outputs.front().dim() ||
                        chunk.scalar_type() != outputs.front().scalar_type() ||
                        chunk.device() != outputs.front().device() ||
                        !trim_matches(chunk, outputs.front())) {
                        assemblable = false;
                        break;
                    }
                }
                torch::Tensor output_tensor;
                if (outputs.size() == 1 && outputs.front().dim() > 0) {
                    output_tensor = outputs.front();
                } else if (assemblable) {
                    long long total_rows = 0;
                    for (const auto& chunk : outputs) total_rows += chunk.size(0);
                    std::vector<int64_t> assembled_shape = outputs.front().sizes().vec();
                    assembled_shape[0] = total_rows;
                    output_tensor = torch::empty(assembled_shape, outputs.front().options());
                    long long row_offset = 0;
                    for (const auto& chunk : outputs) {
                        const long long rows = chunk.size(0);
                        output_tensor.slice(0, row_offset, row_offset + rows).copy_(chunk);
                        row_offset += rows;
                    }
                } else {
                    output_tensor = torch::cat(outputs, 0);
                }
#ifdef PHYDLL_HAS_CUDA_STREAM
                if (torch_device.is_cuda()) {
                    c10::cuda::getCurrentCUDAStream(torch_device.index()).synchronize();
                }
#endif
                #ifdef USE_SCOREP
                if (profile_details) SCOREP_USER_REGION_END(handle_dl_torch_forward);
                #endif
                #ifdef USE_SCOREP
                if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_d2h, "dl_d2h", SCOREP_USER_REGION_TYPE_COMMON);
                #endif
                output_tensor = output_tensor.to(torch::kCPU).contiguous().view({-1});
                #ifdef USE_SCOREP
                if (profile_details) SCOREP_USER_REGION_END(handle_dl_d2h);
                #endif

                const bool output_is_double = (output_tensor.scalar_type() == torch::kFloat64);
                const double* output_ptr_d = output_is_double ? output_tensor.data_ptr<double>() : nullptr;
                const float* output_ptr_f = output_is_double ? nullptr : output_tensor.data_ptr<float>();
                auto read_output = [&](long long idx) -> double {
                    return output_is_double
                        ? output_ptr_d[static_cast<size_t>(idx)]
                        : static_cast<double>(output_ptr_f[static_cast<size_t>(idx)]);
                };
                const long long outputs_per_rank_used = static_cast<long long>(total_output_size) / batch_size;

                const int64_t produced = static_cast<int64_t>(output_tensor.numel());
                if (produced != total_output_size) {
                    std::fprintf(stderr,
                                 "[PHYDLL:DL] ERROR: Torch model produced %lld elements but metadata declared %lld. Refusing to send mismatched output.\n",
                                 (long long)produced, (long long)total_output_size);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }

                offset_so_far = 0;
                long long dest_rank_start = 0;
                #ifdef USE_SCOREP
                if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_output_reorder, "dl_output_reorder", SCOREP_USER_REGION_TYPE_COMMON);
                #endif
                if (uniform_chunks) {
                    const long long dl_count = runtime.dl_count();
                    const long long agg = runtime.field_size();
                    std::vector<long long> agg_offsets(ndest + 1, 0);
                    std::vector<long long> out_offsets(ndest + 1, 0);
                    for (int i = 0; i < ndest; ++i) {
                        agg_offsets[i + 1] = agg_offsets[i] + rank_field_sizes[i];
                        out_offsets[i + 1] = out_offsets[i] + rank_total_output[i];
                    }
                    for (int i = 0; i < ndest; ++i) {
                        const long long g_r = rank_field_sizes[i];
                        for (long long f = 0; f < dl_count; ++f) {
                            const long long src_base = out_offsets[i] + f * g_r;
                            const long long dst_base = f * agg + agg_offsets[i];
                            for (long long b = 0; b < g_r; ++b) {
                                output[static_cast<size_t>(dst_base + b)] =
                                    read_output(src_base + b);
                            }
                        }
                    }
                } else {
                    for (int i = 0; i < ndest; ++i) {
                        long long rank_batch = rank_batch_sizes[i];
                        for (long long s = 0; s < rank_batch; ++s) {
                            long long dest_start = dest_rank_start + s * outputs_per_rank_used;
                            long long src_start = (offset_so_far + s) * outputs_per_rank_used;
                            for (long long j = 0; j < outputs_per_rank_used; ++j) {
                                output[dest_start + j] = read_output(src_start + j);
                            }
                        }
                        offset_so_far += rank_batch;
                        dest_rank_start += rank_field_sizes[i];
                    }
                }
                #ifdef USE_SCOREP
                if (profile_details) SCOREP_USER_REGION_END(handle_dl_output_reorder);
                #endif
                used_model = true;
            } catch (const c10::Error &e) {
                std::cerr << "[PHYDLL:DL] forward failed: " << e.what() << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            } catch (const std::exception &e) {
                std::cerr << "[PHYDLL:DL] forward exception: " << e.what() << std::endl;
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
#endif

        if (!used_model) {
            const size_t out_copy = std::min(frame.data.size(), output.size());
            for (size_t i = 0; i < out_copy; ++i) {
                output[i] = -frame.data[i];
            }
        }

#ifdef PHYDLL_DL_USE_TENSORFLOW
        if (use_tf && meta_initialized && !used_model) {
            // ---- input extraction (float32; same layout logic as torch) ----
            input.resize(static_cast<size_t>(total_input_size));
            std::fill(input.begin(), input.end(), 0.0f);
            const int ndest = phydll_get_ndest();
            long long batch_size = 0;
            for (int i = 0; i < ndest; ++i) {
                batch_size += rank_batch_sizes[i];
            }

            long long offset_so_far = 0;
            long long src_rank_start = 0;
            // per-source offsets into the flat input/output staging buffers
            std::vector<long long> in_offsets(ndest + 1, 0);
            std::vector<long long> out_offsets(ndest + 1, 0);
            for (int i = 0; i < ndest; ++i) {
                in_offsets[i + 1] = in_offsets[i] + rank_total_input[i];
                out_offsets[i + 1] = out_offsets[i] + rank_total_output[i];
            }
            if (uniform_chunks) {
                const long long phy_count = rank_phy_count[0];
                const long long agg = runtime.field_size();
                std::vector<long long> agg_offsets(ndest + 1, 0);
                for (int i = 0; i < ndest; ++i) {
                    agg_offsets[i + 1] = agg_offsets[i] + rank_field_sizes[i];
                }
                for (int i = 0; i < ndest; ++i) {
                    const long long g_r = rank_field_sizes[i];
                    for (long long f = 0; f < phy_count; ++f) {
                        const long long src_base = f * agg + agg_offsets[i];
                        const long long dst_base = in_offsets[i] + f * g_r;
                        for (long long b = 0; b < g_r; ++b) {
                            input[static_cast<size_t>(dst_base + b)] =
                                static_cast<float>(frame.data[static_cast<size_t>(src_base + b)]);
                        }
                    }
                }
            } else {
                const long long input_per_rank_used =
                    static_cast<long long>(total_input_size) / batch_size;
                for (int i = 0; i < ndest; ++i) {
                    const long long rank_batch = rank_batch_sizes[i];
                    for (long long s = 0; s < rank_batch; ++s) {
                        const long long src_start = src_rank_start + s * input_per_rank_used;
                        const long long dest_start = (offset_so_far + s) * input_per_rank_used;
                        for (long long j = 0; j < input_per_rank_used; ++j) {
                            input[static_cast<size_t>(dest_start + j)] =
                                static_cast<float>(frame.data[static_cast<size_t>(src_start + j)]);
                        }
                    }
                    offset_so_far += rank_batch;
                    src_rank_start += rank_field_sizes[i];
                }
            }

            // ---- shape-grouped forward ----
            // Uneven domain splits give the sources different per-rank input
            // shapes (e.g. 6x16x64 and 5x16x64), so a single rectangular
            // batched tensor is impossible. Group the sources by their
            // trailing shape and run one TF_SessionRun per group; the batch
            // dimension stays dynamic.
            struct TfGroup {
                std::vector<int64_t> tail;   // trailing dims (D,H,W,...,C)
                std::vector<int> sources;   // member source indices
                int64_t per_sample_in = 0;
                int64_t per_sample_out = 0;
            };
            static std::vector<TfGroup> tf_groups;
            static bool tf_groups_ready = false;
            if (!tf_groups_ready) {
                std::map<std::vector<int64_t>, int> group_index;
                for (int i = 0; i < ndest; ++i) {
                    std::vector<int64_t> tail;
                    int64_t per_sample_in = 1;
                    const auto &shape = rank_input_shapes[i];
                    if (shape.size() > 1) {
                        for (size_t d = 1; d < shape.size(); ++d) {
                            tail.push_back(shape[d]);
                            per_sample_in *= shape[d];
                        }
                    } else {
                        tail.push_back(rank_total_input[i] / std::max(1LL, rank_batch_sizes[i]));
                        per_sample_in = tail.back();
                    }
                    auto it = group_index.find(tail);
                    int g;
                    if (it == group_index.end()) {
                        g = static_cast<int>(tf_groups.size());
                        group_index[tail] = g;
                        TfGroup grp;
                        grp.tail = tail;
                        grp.per_sample_in = per_sample_in;
                        grp.per_sample_out = rank_total_output[i] /
                                             std::max(1LL, rank_batch_sizes[i]);
                        tf_groups.push_back(grp);
                    } else {
                        g = it->second;
                    }
                    tf_groups[g].sources.push_back(i);
                }
                std::fprintf(stderr,
                             "[PHYDLL:DL] TF shape groups: %zu (batched per group: ",
                             tf_groups.size());
                for (const auto &g : tf_groups) {
                    std::fprintf(stderr, "%zu%s ", g.sources.size(),
                                 (&g == &tf_groups.back()) ? "" : "+");
                }
                std::fprintf(stderr, ")\n");
                tf_groups_ready = true;

                // Warm up each shape group with a dummy run: the first
                // SessionRun for a shape pays host-side cuDNN autotuning and
                // PTX JIT (this TF build ships no sm_90 SASS), which can
                // take minutes on a single core. Paying it here keeps it out
                // of the coupling loop.
                for (const auto &g : tf_groups) {
                    const int64_t n = static_cast<int64_t>(g.sources.size());
                    std::vector<float> warm_in(static_cast<size_t>(n * g.per_sample_in), 0.0f);
                    std::vector<int64_t> wdims;
                    wdims.push_back(n);
                    for (const auto d : g.tail) {
                        wdims.push_back(d);
                    }
                    TF_Tensor *win =
                        TF_NewTensor(TF_FLOAT, wdims.data(), static_cast<int>(wdims.size()),
                                    warm_in.data(), warm_in.size() * sizeof(float),
                                    [](void *, size_t, void *) {}, nullptr);
                    TF_Tensor *wout = nullptr;
                    TF_Status *wstatus = TF_NewStatus();
                    const auto t0 = std::chrono::steady_clock::now();
                    TF_SessionRun(tf_session, nullptr, &tf_input_op, &win, 1,
                                  &tf_output_op, &wout, 1, nullptr, 0, nullptr, wstatus);
                    const double dt = std::chrono::duration<double>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count();
                    std::fprintf(stderr,
                                 "[PHYDLL:DL] TF warmup (batch %lld): rc=%d in %.1fs\n",
                                 (long long)n, TF_GetCode(wstatus), dt);
                    TF_DeleteStatus(wstatus);
                    if (win) TF_DeleteTensor(win);
                    if (wout) TF_DeleteTensor(wout);
                }
            }

            std::vector<float> out_flat(static_cast<size_t>(total_output_size), 0.0f);
            std::vector<float> group_scratch;
            for (const auto &g : tf_groups) {
                const int64_t n = static_cast<int64_t>(g.sources.size());
                group_scratch.resize(static_cast<size_t>(n * g.per_sample_in));
                for (size_t m = 0; m < g.sources.size(); ++m) {
                    const long long src = in_offsets[g.sources[m]] +
                                          0; // batch_sizes are 1 in the uniform split case
                    std::memcpy(group_scratch.data() + m * static_cast<size_t>(g.per_sample_in),
                                input.data() + static_cast<size_t>(in_offsets[g.sources[m]]),
                                static_cast<size_t>(g.per_sample_in) * sizeof(float));
                }
                std::vector<int64_t> dims;
                dims.push_back(n);
                for (const auto d : g.tail) {
                    dims.push_back(d);
                }
                TF_Tensor *input_tensor =
                    TF_NewTensor(TF_FLOAT, dims.data(), static_cast<int>(dims.size()),
                                 group_scratch.data(),
                                 static_cast<size_t>(n * g.per_sample_in) * sizeof(float),
                                 [](void *, size_t, void *) {}, nullptr);
                TF_Tensor *output_tensor = nullptr;
                TF_Status *run_status = TF_NewStatus();
                TF_SessionRun(tf_session, nullptr, &tf_input_op, &input_tensor, 1,
                              &tf_output_op, &output_tensor, 1, nullptr, 0, nullptr, run_status);
                if (TF_GetCode(run_status) != TF_OK) {
                    std::fprintf(stderr, "[PHYDLL:DL] ERROR: TF_SessionRun failed: %s\n",
                                 TF_Message(run_status));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                TF_DeleteStatus(run_status);

                if (TF_TensorElementCount(output_tensor) != n * g.per_sample_out) {
                    std::fprintf(stderr,
                                 "[PHYDLL:DL] ERROR: TF group produced %lld elements, expected "
                                 "%lld.\n",
                                 (long long)TF_TensorElementCount(output_tensor),
                                 (long long)(n * g.per_sample_out));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                const float *out_ptr = static_cast<const float *>(TF_TensorData(output_tensor));
                for (size_t m = 0; m < g.sources.size(); ++m) {
                    std::memcpy(out_flat.data() + static_cast<size_t>(out_offsets[g.sources[m]]),
                                out_ptr + m * static_cast<size_t>(g.per_sample_out),
                                static_cast<size_t>(g.per_sample_out) * sizeof(float));
                }
                TF_DeleteTensor(input_tensor);
                TF_DeleteTensor(output_tensor);
            }
            auto read_output = [&](long long idx) -> double {
                return static_cast<double>(out_flat[static_cast<size_t>(idx)]);
            };

            // ---- output reorder (same layout logic as torch) ----
            offset_so_far = 0;
            long long dest_rank_start = 0;
            if (uniform_chunks) {
                const long long dl_count = runtime.dl_count();
                const long long agg = runtime.field_size();
                std::vector<long long> agg_offsets(ndest + 1, 0);
                for (int i = 0; i < ndest; ++i) {
                    agg_offsets[i + 1] = agg_offsets[i] + rank_field_sizes[i];
                }
                for (int i = 0; i < ndest; ++i) {
                    const long long g_r = rank_field_sizes[i];
                    for (long long f = 0; f < dl_count; ++f) {
                        const long long src_base = out_offsets[i] + f * g_r;
                        const long long dst_base = f * agg + agg_offsets[i];
                        for (long long b = 0; b < g_r; ++b) {
                            output[static_cast<size_t>(dst_base + b)] = read_output(src_base + b);
                        }
                    }
                }
            } else {
                const long long outputs_per_rank_used =
                    static_cast<long long>(total_output_size) / batch_size;
                for (int i = 0; i < ndest; ++i) {
                    const long long rank_batch = rank_batch_sizes[i];
                    for (long long s = 0; s < rank_batch; ++s) {
                        const long long dest_start = dest_rank_start + s * outputs_per_rank_used;
                        const long long src_start = (offset_so_far + s) * outputs_per_rank_used;
                        for (long long j = 0; j < outputs_per_rank_used; ++j) {
                            output[static_cast<size_t>(dest_start + j)] = read_output(src_start + j);
                        }
                    }
                    offset_so_far += rank_batch;
                    dest_rank_start += rank_field_sizes[i];
                }
            }
            used_model = true;
        }
#endif

        #ifdef USE_SCOREP
        if (profile_details) SCOREP_USER_REGION_BEGIN(handle_dl_send_output, "dl_send_output", SCOREP_USER_REGION_TYPE_COMMON);
        #endif
        runtime.send_output(output);
        #ifdef USE_SCOREP
        if (profile_details) SCOREP_USER_REGION_END(handle_dl_send_output);
        if (profile_steady) SCOREP_USER_REGION_END(handle_dl_inference_steady);
        #endif
#ifndef FORWARD_CPU_DIAGNOSTIC
        std::fprintf(stderr, "[PHYDLL:DL] sent output for frame %llu\n", (unsigned long long)frame_id); std::fflush(stderr);
#endif

        ++frame_id;
    }
    std::fprintf(stderr, "[PHYDLL:DL] exited main loop after %llu frames\n", (unsigned long long)frame_id); std::fflush(stderr);

    phydll_finalize();
    runtime.free_control_comm();
    if (const char* barrier_env = std::getenv("PHYDLL_MPMD_SHUTDOWN_BARRIER");
        barrier_env != nullptr && std::strcmp(barrier_env, "1") == 0) {
        std::fprintf(stderr, "[PHYDLL:DL] waiting for solver teardown\n");
        std::fflush(stderr);
        MPI_Barrier(MPI_COMM_WORLD);
    }
    MPI_Finalize();
    std::fprintf(stderr, "[PHYDLL:DL] client exiting cleanly\n");
    std::fflush(stderr);
    return 0;
}
