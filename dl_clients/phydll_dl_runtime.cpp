#include "phydll_dl_runtime.hpp"
#ifdef USE_SCOREP
#if __has_include(<scorep/SCOREP_User.h>)
#include <scorep/SCOREP_User.h>
#elif __has_include(<SCOREP_User.h>)
#include <SCOREP_User.h>
#endif
SCOREP_USER_REGION_DEFINE(handle_dl_recv);
SCOREP_USER_REGION_DEFINE(handle_dl_send);
SCOREP_USER_REGION_DEFINE(handle_dl_frame_copy);
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <cstdlib>

namespace phydll_dl {
namespace {
constexpr int kHeaderMagicIndex = 0;
constexpr int kHeaderVersionIndex = 1;
constexpr int kHeaderPhaseIndex = 2;
constexpr int kHeaderPhyRankIndex = 3;
constexpr int kHeaderNumInputsIndex = 4;
constexpr int kHeaderNumOutputsIndex = 5;
constexpr int kHeaderTotalInputIndex = 6;
constexpr int kHeaderTotalOutputIndex = 7;
constexpr int kHeaderDtypeIndex = 8;
constexpr int kHeaderLayoutIndex = 9;
constexpr int kHeaderModelLenIndex = 10;
constexpr int kHeaderBackendLenIndex = 11;
constexpr int kHeaderDeviceLenIndex = 12;
constexpr int kHeaderLengthIndex = 13;
constexpr int kHeaderFixedCount = 14;

int64_t as_int64(double value) {
    return static_cast<int64_t>(value);
}

std::string decode_string(const std::vector<double>& buffer, size_t start, size_t length) {
    std::string out;
    out.reserve(length);
    for (size_t i = 0; i < length; ++i) {
        const auto code = static_cast<int>(buffer[start + i]);
        out.push_back(static_cast<char>(code));
    }
    return out;
}

void encode_string(const std::string& value, std::vector<double>& buffer, size_t start) {
    for (size_t i = 0; i < value.size(); ++i) {
        buffer[start + i] = static_cast<double>(static_cast<unsigned char>(value[i]));
    }
}

MetaPhase to_phase(double value) {
    return static_cast<MetaPhase>(static_cast<int>(value));
}
} // namespace

DlRuntime::DlRuntime(int dl_count) : dl_count_(dl_count) {}

DlRuntime::~DlRuntime() {
    // We do NOT free output_ptrs_ here because phydll_finalize
    // (called in dl_client.cpp main) will free them.
}

void DlRuntime::initialize() {
    if (initialized_) {
        return;
    }
    std::fprintf(stderr, "[PHYDLL:DL] runtime before phydll_init\n");
    std::fflush(stderr);
    phydll_init(const_cast<char*>("dl"));
    // Control communicator for the readiness tokens. By default this is a
    // dup of MPI_COMM_WORLD (private context, as in the original design —
    // other couplings rely on this). MPMD integrations in which the solver
    // ranks never join a world-collective dup (they live on the split PHY
    // communicator and perform extra world collectives around PhyDLL's own
    // split) must set PHYDLL_DL_DUP_CONTROL_COMM=0: the dup would deadlock
    // there, and the point-to-point tokens work on the world directly.
    control_comm_ = MPI_COMM_WORLD;
    control_comm_owned_ = false;
    const char *dup_env = std::getenv("PHYDLL_DL_DUP_CONTROL_COMM");
    if (dup_env == nullptr || std::strcmp(dup_env, "0") != 0) {
        MPI_Comm_dup(MPI_COMM_WORLD, &control_comm_);
        control_comm_owned_ = true;
    }
    std::fprintf(stderr, "[PHYDLL:DL] runtime after phydll_init\n");
    std::fflush(stderr);
    std::fprintf(stderr, "[PHYDLL:DL] runtime before phydll_define_dl count=%d\n", dl_count_);
    std::fflush(stderr);
    phydll_define_dl(dl_count_);
    std::fprintf(stderr, "[PHYDLL:DL] runtime after phydll_define_dl\n");
    std::fflush(stderr);
    phydll_get_field_size(&field_size_);
    phydll_get_field_counts(&phy_count_, &dl_count_);
    source_count_ = phydll_get_ndest();
    if (field_size_ <= 0) {
        throw std::runtime_error("PhyDLL returned invalid field size.");
    }
    if (phy_count_ <= 0 || dl_count_ <= 0 || source_count_ <= 0) {
        throw std::runtime_error("PhyDLL returned invalid field counts.");
    }
    
    meta_buffer_.resize(static_cast<size_t>(field_size_));
    data_buffer_.resize(static_cast<size_t>(field_size_));
    meta_out_buffer_.resize(static_cast<size_t>(field_size_));
    
    // Allocate individual buffers for each field to satisfy PhyDLL's ownership/freeing model
    output_ptrs_.resize(static_cast<size_t>(dl_count_));
    for (int i = 0; i < dl_count_; ++i) {
        output_ptrs_[i] = (double*)malloc(static_cast<size_t>(field_size_) * sizeof(double));
        if (!output_ptrs_[i]) {
            throw std::runtime_error("Failed to allocate output buffer.");
        }
    }

    initialized_ = true;
}

bool DlRuntime::is_running() const {
    return phydll_is_phy_signal();
}

void DlRuntime::receive_frame(Frame& frame) {
    if (!initialized_) {
        initialize();
    }

    const bool profile_details = detailed_profile_enabled_;
    // Reclaim the previous frame only after the serial caller has finished using it.
    combined_data_.swap(frame.data);
    reset_buffers();
    receive_fields();

#ifdef USE_SCOREP
    if (profile_details) {
        SCOREP_USER_REGION_BEGIN(handle_dl_frame_copy, "dl_frame_copy", SCOREP_USER_REGION_TYPE_COMMON);
    }
#endif
    frame.data.swap(combined_data_);
    frame.has_meta = false;
#ifdef USE_SCOREP
    if (profile_details) {
        SCOREP_USER_REGION_END(handle_dl_frame_copy);
    }
#endif
}

void DlRuntime::send_output(const std::vector<double>& output) {
    if (!initialized_) {
        initialize();
    }

    const size_t total_expected = static_cast<size_t>(field_size_) * static_cast<size_t>(dl_count_);
    if (output.size() > total_expected) {
        throw std::runtime_error("Output data exceeds registered field size.");
    }

    const bool profile_details = detailed_profile_enabled_;

    #ifdef USE_SCOREP
    if (profile_details) {
        SCOREP_USER_REGION_BEGIN(handle_dl_send, "dl_send", SCOREP_USER_REGION_TYPE_COMMON);
    }
    #endif

    char out_label[] = "DL-OUT";
    for (int i = 0; i < dl_count_; ++i) {
        std::memset(output_ptrs_[i], 0, static_cast<size_t>(field_size_) * sizeof(double));
        
        // Copy relevant chunk if available
        const size_t offset = static_cast<size_t>(i) * static_cast<size_t>(field_size_);
        if (offset < output.size()) {
            const size_t to_copy = std::min(static_cast<size_t>(field_size_), output.size() - offset);
            std::copy(output.begin() + offset, output.begin() + offset + to_copy, output_ptrs_[i]);
        }

        // We MUST call phydll_set_field for EACH of the dl_count_ fields
        phydll_set_field(&output_ptrs_[i], out_label);
    }
    
    std::vector<MPI_Request> readiness_requests;
    if (solver_readiness_wait_) {
        readiness_requests.resize(source_count_, MPI_REQUEST_NULL);
        for (int i = 0; i < source_count_; ++i)
            MPI_Isend(&frame_id_, 1, MPI_UINT64_T, phydll_get_dest()[i], 0,
                      control_comm_, &readiness_requests[i]);
    }
    phydll_send();
    if (!readiness_requests.empty())
        MPI_Waitall(source_count_, readiness_requests.data(), MPI_STATUSES_IGNORE);
    ++frame_id_;

    // Preserve the legacy first-response latch unless the client owns the frame gate.
    if (!externally_gated_profile_) detailed_profile_enabled_ = true;

#ifdef USE_SCOREP
    if (profile_details) {
        SCOREP_USER_REGION_END(handle_dl_send);
    }
    #endif
}

void DlRuntime::free_control_comm() {
    // control_comm_ aliases MPI_COMM_WORLD in MPMD mode; never free it.
    if (control_comm_owned_) MPI_Comm_free(&control_comm_);
}

void DlRuntime::receive_fields() {
    const bool profile_details = detailed_profile_enabled_;
#ifdef USE_SCOREP
    if (profile_details) {
        SCOREP_USER_REGION_BEGIN(handle_dl_recv, "dl_recv", SCOREP_USER_REGION_TYPE_COMMON);
    }
    #endif
    phydll_irecv();
    phydll_wait_irecv();

    const size_t total = static_cast<size_t>(field_size_) * static_cast<size_t>(phy_count_);
    combined_data_.clear();
    combined_data_.resize(total);

    // Borrow PhyDLL's receive buffer instead of malloc'ing and freeing a copy
    // per field. The view is valid until the next irecv cycle, so copy it out
    // into combined_data_ immediately (one copy, no allocation churn).
    const double* buffer_ptr = nullptr;
    char label[64] = {0};
    size_t write_offset = 0;

    for (int i = 0; i < phy_count_; ++i) {
        buffer_ptr = nullptr;
        std::memset(label, 0, sizeof(label));
        phydll_get_field_view(&buffer_ptr, label);

        // Accept the packed-mode label ("PHY-DATA") and the uniform_chunks
        // labels ("PHY-IN-###"). Metadata travels out-of-band, so every
        // received field is data.
        const bool is_data_field = std::string(label) == "PHY-DATA" ||
                                   std::strncmp(label, "PHY-IN-", 7) == 0;
        if (buffer_ptr && is_data_field) {
            std::copy(buffer_ptr, buffer_ptr + field_size_, combined_data_.begin() + write_offset);
            write_offset += static_cast<size_t>(field_size_);
        }
        // buffer_ptr is borrowed from PhyDLL; do not free it.
    }
    combined_data_.resize(write_offset);
#ifdef USE_SCOREP
    if (profile_details) {
        SCOREP_USER_REGION_END(handle_dl_recv);
    }
    #endif
}

void DlRuntime::reset_buffers() {
    std::fill(meta_buffer_.begin(), meta_buffer_.end(), 0.0);
    std::fill(data_buffer_.begin(), data_buffer_.end(), 0.0);
    combined_data_.clear();
}

MetaBatch DlRuntime::parse_meta(const std::vector<double>& buffer) {
    MetaBatch batch;
    size_t offset = 0;
    while (offset + kHeaderFixedCount <= buffer.size()) {
        if (buffer[offset + kHeaderMagicIndex] != kMetaMagic) {
            break;
        }
        const int version = static_cast<int>(buffer[offset + kHeaderVersionIndex]);
        if (version != kMetaVersion) {
            break;
        }

        const int header_len = static_cast<int>(buffer[offset + kHeaderLengthIndex]);
        if (header_len <= 0 || offset + static_cast<size_t>(header_len) > buffer.size()) {
            break;
        }

        MetaEntry entry;
        entry.phy_rank = static_cast<int>(buffer[offset + kHeaderPhyRankIndex]);
        entry.num_inputs = static_cast<int>(buffer[offset + kHeaderNumInputsIndex]);
        entry.num_outputs = static_cast<int>(buffer[offset + kHeaderNumOutputsIndex]);
        entry.total_input_size = as_int64(buffer[offset + kHeaderTotalInputIndex]);
        entry.total_output_size = as_int64(buffer[offset + kHeaderTotalOutputIndex]);
        entry.dtype = static_cast<int>(buffer[offset + kHeaderDtypeIndex]);
        entry.layout = static_cast<int>(buffer[offset + kHeaderLayoutIndex]);

        const size_t model_len = static_cast<size_t>(buffer[offset + kHeaderModelLenIndex]);
        const size_t backend_len = static_cast<size_t>(buffer[offset + kHeaderBackendLenIndex]);
        const size_t device_len = static_cast<size_t>(buffer[offset + kHeaderDeviceLenIndex]);

        size_t cursor = offset + kHeaderFixedCount;
        entry.model_path = decode_string(buffer, cursor, model_len);
        cursor += model_len;
        entry.backend = decode_string(buffer, cursor, backend_len);
        cursor += backend_len;
        entry.device = decode_string(buffer, cursor, device_len);
        cursor += device_len;

        entry.input_sizes.clear();
        entry.output_sizes.clear();
        entry.input_sizes.reserve(entry.num_inputs);
        entry.output_sizes.reserve(entry.num_outputs);

        for (int i = 0; i < entry.num_inputs; ++i) {
            entry.input_sizes.push_back(as_int64(buffer[cursor + i]));
        }
        cursor += static_cast<size_t>(entry.num_inputs);
        for (int i = 0; i < entry.num_outputs; ++i) {
            entry.output_sizes.push_back(as_int64(buffer[cursor + i]));
        }

        batch.entries.push_back(std::move(entry));
        batch.phase = to_phase(buffer[offset + kHeaderPhaseIndex]);
        offset += static_cast<size_t>(header_len);
    }
    return batch;
}

std::vector<double> build_meta_buffer(const MetaEntry& entry, MetaPhase phase, int field_size) {
    const size_t model_len = entry.model_path.size();
    const size_t backend_len = entry.backend.size();
    const size_t device_len = entry.device.size();

    const size_t header_len = kHeaderFixedCount + model_len + backend_len + device_len +
                              entry.input_sizes.size() + entry.output_sizes.size();
    if (field_size < static_cast<int>(header_len)) {
        throw std::runtime_error("Meta header larger than field size.");
    }

    std::vector<double> buffer(static_cast<size_t>(field_size), 0.0);
    buffer[kHeaderMagicIndex] = kMetaMagic;
    buffer[kHeaderVersionIndex] = static_cast<double>(kMetaVersion);
    buffer[kHeaderPhaseIndex] = static_cast<double>(static_cast<int>(phase));
    buffer[kHeaderPhyRankIndex] = static_cast<double>(entry.phy_rank);
    buffer[kHeaderNumInputsIndex] = static_cast<double>(entry.num_inputs);
    buffer[kHeaderNumOutputsIndex] = static_cast<double>(entry.num_outputs);
    buffer[kHeaderTotalInputIndex] = static_cast<double>(entry.total_input_size);
    buffer[kHeaderTotalOutputIndex] = static_cast<double>(entry.total_output_size);
    buffer[kHeaderDtypeIndex] = static_cast<double>(entry.dtype);
    buffer[kHeaderLayoutIndex] = static_cast<double>(entry.layout);
    buffer[kHeaderModelLenIndex] = static_cast<double>(model_len);
    buffer[kHeaderBackendLenIndex] = static_cast<double>(backend_len);
    buffer[kHeaderDeviceLenIndex] = static_cast<double>(device_len);
    buffer[kHeaderLengthIndex] = static_cast<double>(field_size);

    size_t cursor = kHeaderFixedCount;
    encode_string(entry.model_path, buffer, cursor);
    cursor += model_len;
    encode_string(entry.backend, buffer, cursor);
    cursor += backend_len;
    encode_string(entry.device, buffer, cursor);
    cursor += device_len;

    for (const auto size : entry.input_sizes) {
        buffer[cursor++] = static_cast<double>(size);
    }
    for (const auto size : entry.output_sizes) {
        buffer[cursor++] = static_cast<double>(size);
    }

    return buffer;
}

} // namespace phydll_dl
