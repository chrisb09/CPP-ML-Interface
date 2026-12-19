#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(MPI_FOUND) || __has_include(<mpi.h>)
#include <mpi.h>
#include <numeric>
#endif
/**
 * @file smartsim_key_balancing.hpp
 * @brief Hash slot calculation and key distribution balancing for clustered SmartSim Redis backends.
 */

namespace mlcoupling::smartsim_key_balancing {

constexpr std::uint16_t redis_slot_count = 16384;

/**
 * @brief Computes CRC16-XMODEM checksum for Redis hash tags.
 * @param value String slice to hash.
 * @return 16-bit CRC checksum.
 */
inline std::uint16_t crc16_xmodem(std::string_view value)
{
    std::uint16_t crc = 0;
    for (const unsigned char byte : value) {
        crc ^= static_cast<std::uint16_t>(byte) << 8;
        for (int bit = 0; bit < 8; ++bit) {
            crc = static_cast<std::uint16_t>((crc & 0x8000U) != 0U
                                                 ? (crc << 1) ^ 0x1021U
                                                 : crc << 1);
        }
    }
    return crc;
}

/**
 * @brief Computes Redis cluster hash slot for a given key or hash tag.
 * @param tag Key or hash tag.
 * @return Slot index in range [0, 16383].
 */
inline std::uint16_t redis_hash_slot(std::string_view tag)
{
    return static_cast<std::uint16_t>(crc16_xmodem(tag) % redis_slot_count);
}

/**
 * @brief Checks whether balanced keys are enabled via `SMARTSIM_BALANCED_KEYS=1`.
 * @return True if enabled in environment.
 */
inline bool enabled_from_environment()
{
    const char* value = std::getenv("SMARTSIM_BALANCED_KEYS");
    return value != nullptr && std::string_view(value) == "1";
}

/**
 * @brief Balances tensor keys uniformly across clustered Redis database nodes.
 *
 * Appends `{tag}` prefixes to keys to guarantee that data and execution requests
 * target the optimal database node, avoiding communication bottlenecks.
 *
 * @ingroup cpp_config
 */
// Redis Cluster assigns an initially balanced cluster contiguous, equally sized
// slot ranges. Query CLUSTER SLOTS when a cluster has been resharded.
class RedisKeyBalancer
{
public:
    RedisKeyBalancer() = default;

    RedisKeyBalancer(int rank, int inference_streams_per_node, int ml_nodes, bool enabled)
        : enabled_(enabled)
    {
        if (!enabled_) {
            return;
        }
        if (rank < 0 || inference_streams_per_node < 0 || ml_nodes < 1 || ml_nodes > redis_slot_count) {
            throw std::invalid_argument(
                "SMARTSIM_BALANCED_KEYS requires non-negative rank, a non-negative inference stream count, "
                "and 1..16384 ML nodes");
        }

        target_shard_ = shard_for_rank(rank, inference_streams_per_node, ml_nodes);
        tags_.reserve(static_cast<std::size_t>(ml_nodes));
        for (int shard = 0; shard < ml_nodes; ++shard) {
            tags_.push_back(make_tag(shard, ml_nodes));
        }
    }

    static RedisKeyBalancer from_environment(int rank, int gpus_per_node, int ml_nodes)
    {
        return RedisKeyBalancer(rank, gpus_per_node, ml_nodes, enabled_from_environment());
    }

    bool enabled() const noexcept { return enabled_; }

    int target_shard() const noexcept { return target_shard_; }

    const std::vector<std::string>& tags() const noexcept { return tags_; }

    std::string prefix_key(std::string_view key) const
    {
        if (!enabled_) {
            return std::string(key);
        }
        return "{" + tags_.at(static_cast<std::size_t>(target_shard_)) + "}." + std::string(key);
    }

    static int shard_for_rank(int rank, int inference_streams_per_node, int ml_nodes)
    {
        if (rank < 0 || inference_streams_per_node < 0 || ml_nodes < 1) {
            throw std::invalid_argument("invalid SmartSim rank-to-shard configuration");
        }
        // CPU inference has no device index, so it is one stream per node.
        const int streams = inference_streams_per_node > 0 ? inference_streams_per_node : 1;
        return (rank / streams) % ml_nodes;
    }

    static std::uint16_t slot_first(int shard, int ml_nodes)
    {
        validate_shard(shard, ml_nodes);
        return static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(shard) * redis_slot_count) / ml_nodes);
    }

    static std::uint16_t slot_last(int shard, int ml_nodes)
    {
        validate_shard(shard, ml_nodes);
        return static_cast<std::uint16_t>(
            ((static_cast<std::uint32_t>(shard + 1) * redis_slot_count) / ml_nodes) - 1U);
    }

private:
    static void validate_shard(int shard, int ml_nodes)
    {
        if (shard < 0 || shard >= ml_nodes || ml_nodes < 1 || ml_nodes > redis_slot_count) {
            throw std::invalid_argument("invalid SmartSim shard configuration");
        }
    }

    static std::string make_tag(int shard, int ml_nodes)
    {
        const std::uint16_t first = slot_first(shard, ml_nodes);
        const std::uint16_t last = slot_last(shard, ml_nodes);
        for (std::uint32_t nonce = 0; nonce < 1000000U; ++nonce) {
            const std::string tag = "smartsim-balanced-n" + std::to_string(ml_nodes) +
                                    "-s" + std::to_string(shard) +
                                    "-k" + std::to_string(nonce);
            const std::uint16_t slot = redis_hash_slot(tag);
            if (slot >= first && slot <= last) {
                return tag;
            }
        }
        throw std::runtime_error("failed to generate a Redis hash tag for SmartSim shard");
    }

    bool enabled_ = false;
    int target_shard_ = -1;
    std::vector<std::string> tags_;
};

} // namespace mlcoupling::smartsim_key_balancing

namespace mlcoupling::smartsim_upload_chains {

struct Placement {
    int host;          // Representative rank of the source host.
    std::string shard; // Address of the destination Redis shard.
    int gpu;           // GPU ordinal on that shard.
};

struct Link {
    int previous = -1;
    int next = -1;
    int chain = -1;    // Index within this destination.
    int position = 0;
    int length = 1;
};

// Positions in placements are communicator ranks. Keep source-host neighbours
// together within each destination. Rotate the first host across destinations
// to spread the heads when there are fewer chains than source hosts.
inline std::vector<Link> plan(const std::vector<Placement>& placements, int chains_per_gpu)
{
    if (chains_per_gpu < 1)
        throw std::invalid_argument("SmartSim chains per GPU must be positive");

    std::map<std::pair<std::string, int>, std::map<int, std::vector<int>>> destinations;
    for (int rank = 0; rank < static_cast<int>(placements.size()); ++rank) {
        const auto& p = placements[rank];
        destinations[{p.shard, p.gpu}][p.host].push_back(rank);
    }

    std::vector<Link> links(placements.size());
    std::size_t destination_index = 0;
    for (const auto& destination : destinations) {
        const auto& hosts = destination.second;
        auto host = hosts.begin();
        std::advance(host, destination_index++ % hosts.size());
        std::vector<int> ordered;
        for (std::size_t i = 0; i < hosts.size(); ++i) {
            ordered.insert(ordered.end(), host->second.begin(), host->second.end());
            if (++host == hosts.end())
                host = hosts.begin();
        }

        const int size = static_cast<int>(ordered.size());
        const int count = std::min(chains_per_gpu, size);
        int first = 0;
        for (int chain = 0; chain < count; ++chain) {
            const int length = size / count + (chain < size % count ? 1 : 0);
            for (int pos = 0; pos < length; ++pos) {
                const int index = first + pos;
                links[ordered[index]] = {pos == 0 ? -1 : ordered[index - 1],
                                         pos + 1 == length ? -1 : ordered[index + 1],
                                         chain, pos, length};
            }
            first += length;
        }
    }
    return links;
}

#if defined(MPI_FOUND) || __has_include(<mpi.h>)
class MpiChain {
public:
    MpiChain() = default;
    MpiChain(const MpiChain&) = delete;
    MpiChain& operator=(const MpiChain&) = delete;

    ~MpiChain()
    {
        if (comm_ == MPI_COMM_NULL)
            return;
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized)
            MPI_Comm_free(&comm_);
    }

    void initialize(MPI_Comm app_comm, const std::string& shard, int gpu, int chains_per_gpu)
    {
        MPI_Comm_dup(app_comm, &comm_);
        int rank = 0, size = 0;
        MPI_Comm_rank(comm_, &rank);
        MPI_Comm_size(comm_, &size);

        MPI_Comm local = MPI_COMM_NULL;
        MPI_Comm_split_type(comm_, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
        int host = rank;
        MPI_Bcast(&host, 1, MPI_INT, 0, local);
        MPI_Comm_free(&local);

        const int local_info[] = {host, gpu, static_cast<int>(shard.size()), chains_per_gpu};
        std::vector<int> info(4 * size);
        MPI_Allgather(local_info, 4, MPI_INT, info.data(), 4, MPI_INT, comm_);
        std::vector<int> counts(size), offsets(size);
        for (int i = 0; i < size; ++i) {
            if (info[4 * i + 3] != chains_per_gpu)
                throw std::runtime_error("SmartSim chains per GPU differ across solver ranks");
            counts[i] = info[4 * i + 2];
        }
        std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
        std::vector<char> addresses(std::max(1, offsets.back() + counts.back()));
        MPI_Allgatherv(shard.data(), local_info[2], MPI_CHAR, addresses.data(), counts.data(),
                       offsets.data(), MPI_CHAR, comm_);

        std::vector<Placement> placements;
        placements.reserve(size);
        for (int i = 0; i < size; ++i)
            placements.push_back({info[4 * i], std::string(addresses.data() + offsets[i], counts[i]),
                                  info[4 * i + 1]});
        host_ = host;
        link_ = plan(placements, chains_per_gpu)[rank];
    }

    int host() const noexcept { return host_; }
    const Link& link() const noexcept { return link_; }

    void wait() const
    {
        if (link_.previous >= 0)
            MPI_Recv(nullptr, 0, MPI_BYTE, link_.previous, 0, comm_, MPI_STATUS_IGNORE);
    }

    void release() const
    {
        if (link_.next >= 0)
            MPI_Send(static_cast<const void*>(nullptr), 0, MPI_BYTE, link_.next, 0, comm_);
    }

private:
    MPI_Comm comm_ = MPI_COMM_NULL;
    int host_ = -1;
    Link link_;
};
#endif

} // namespace mlcoupling::smartsim_upload_chains
