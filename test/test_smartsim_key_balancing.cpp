#ifdef NDEBUG
#undef NDEBUG // Keep the planner and MPI assertions active in Release builds.
#endif

#include "smartsim_key_balancing.hpp"

#include <array>
#include <cassert>
#include <string>

using mlcoupling::smartsim_key_balancing::RedisKeyBalancer;
using mlcoupling::smartsim_key_balancing::crc16_xmodem;
using mlcoupling::smartsim_key_balancing::redis_hash_slot;
namespace chains = mlcoupling::smartsim_upload_chains;

static void check_upload_chains()
{
    std::vector<chains::Placement> single_gpu(24, {0, "redis-a", 0});
    const auto contiguous = chains::plan(single_gpu, 4);
    for (int rank = 0; rank < 24; ++rank) {
        assert(contiguous[rank].length == 6);
        assert(contiguous[rank].position == rank % 6);
        assert(contiguous[rank].previous == (rank % 6 == 0 ? -1 : rank - 1));
        assert(contiguous[rank].next == (rank % 6 == 5 ? -1 : rank + 1));
    }

    // Same topology, two different communicator rank orderings, neither of
    // which needs to match Redis routing or Linux CPU order.
    for (bool cyclic : {false, true}) {
        std::vector<chains::Placement> placements;
        for (int rank = 0; rank < 768; ++rank) {
            const int host = cyclic ? rank % 8 : rank / 96;
            const int local = cyclic ? rank / 8 : rank % 96;
            placements.push_back({host, std::to_string((local / 4) % 4), local % 4});
        }
        const auto links = chains::plan(placements, 4);
        std::array<int, 8> heads_per_host{};
        std::map<std::pair<std::string, int>, int> heads_per_destination;
        std::vector<bool> visited(placements.size());
        int cross_host_hops = 0;
        for (int rank = 0; rank < 768; ++rank) {
            if (links[rank].previous >= 0)
                continue;
            const auto& head = placements[rank];
            ++heads_per_host[head.host];
            ++heads_per_destination[{head.shard, head.gpu}];
            int previous = -1;
            int pos = 0;
            for (int member = rank; member >= 0; member = links[member].next) {
                assert(!visited[member]);
                visited[member] = true;
                assert(links[member].length == 12 && links[member].position == pos++);
                assert(links[member].previous == previous);
                assert(placements[member].shard == head.shard && placements[member].gpu == head.gpu);
                if (previous >= 0 && placements[previous].host != placements[member].host)
                    ++cross_host_hops;
                previous = member;
            }
            assert(pos == 12);
        }
        assert(std::all_of(visited.begin(), visited.end(), [](bool seen) { return seen; }));
        assert(heads_per_destination.size() == 16 && cross_host_hops == 64);
        for (const auto& entry : heads_per_destination)
            assert(entry.second == 4);
        for (int heads : heads_per_host)
            assert(heads == 8);
    }

    const auto partial = chains::plan({{0, "a", 0}, {0, "a", 0}, {0, "a", 1}}, 4);
    for (const auto& link : partial)
        assert(link.length == 1 && link.previous == -1 && link.next == -1);
}

#if defined(SMARTSIM_TEST_MPI)
static void check_mpi_upload_chains()
{
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    assert(size >= 5);
    MPI_Comm solver = MPI_COMM_NULL;
    // Exclude one rank and reverse the others. World-rank token addressing or
    // world collectives would fail this check.
    MPI_Comm_split(MPI_COMM_WORLD, rank == 0 ? MPI_UNDEFINED : 0, -rank, &solver);
    if (solver != MPI_COMM_NULL) {
        chains::MpiChain chain;
        int solver_rank = 0, local_size = 0;
        MPI_Comm_rank(solver, &solver_rank);
        MPI_Comm_size(solver, &local_size);
        const bool even = solver_rank % 2 == 0;
        chain.initialize(solver, even ? "redis-a:1234" : "redis-b-with-longer-name:9876", 0, 1);
        assert(chain.host() == 0); // Run this MPI test on a single host.
        assert(chain.link().previous == (solver_rank >= 2 ? solver_rank - 2 : -1));
        assert(chain.link().next == (solver_rank + 2 < local_size ? solver_rank + 2 : -1));
        for (int step = 0; step < 20; ++step) {
            chain.wait();
            chain.release();
        }
        MPI_Comm_free(&solver);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}
#endif

int main(int argc, char** argv)
{
    check_upload_chains();
    assert(crc16_xmodem("123456789") == 0x31C3U);

    const RedisKeyBalancer disabled(0, 4, 4, false);
    assert(disabled.prefix_key("input_0") == "input_0");

    std::array<std::array<int, 4>, 4> four_node_counts{};
    for (int rank = 0; rank < 96; ++rank) {
        const RedisKeyBalancer balancer(rank, 4, 4, true);
        const int shard = balancer.target_shard();
        const int gpu = rank % 4;
        ++four_node_counts[static_cast<std::size_t>(shard)][static_cast<std::size_t>(gpu)];

        for (int tag_shard = 0; tag_shard < 4; ++tag_shard) {
            const auto slot = redis_hash_slot(balancer.tags().at(static_cast<std::size_t>(tag_shard)));
            assert(slot >= RedisKeyBalancer::slot_first(tag_shard, 4));
            assert(slot <= RedisKeyBalancer::slot_last(tag_shard, 4));
        }
        const std::string key = balancer.prefix_key("input_0");
        assert(key.rfind("{", 0) == 0);
    }
    for (const auto& per_shard : four_node_counts) {
        for (const int count : per_shard) {
            assert(count == 6);
        }
    }

    std::array<std::array<int, 2>, 3> three_node_counts{};
    for (int rank = 0; rank < 18; ++rank) {
        const RedisKeyBalancer balancer(rank, 2, 3, true);
        ++three_node_counts[static_cast<std::size_t>(balancer.target_shard())]
                           [static_cast<std::size_t>(rank % 2)];
    }
    for (const auto& per_shard : three_node_counts) {
        for (const int count : per_shard) {
            assert(count == 3);
        }
    }

    std::array<int, 4> cpu_node_counts{};
    for (int rank = 0; rank < 16; ++rank) {
        const RedisKeyBalancer balancer(rank, 0, 4, true);
        ++cpu_node_counts[static_cast<std::size_t>(balancer.target_shard())];
    }
    for (const int count : cpu_node_counts) {
        assert(count == 4);
    }
#if defined(SMARTSIM_TEST_MPI)
    MPI_Init(&argc, &argv);
    check_mpi_upload_chains();
    MPI_Finalize();
#else
    (void)argc;
    (void)argv;
#endif
}
