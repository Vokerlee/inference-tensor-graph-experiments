#include "pbqp_packet.hpp"
#include "pbqp_dispatch.hpp"

constexpr unsigned Tile = 1024;

struct Winner {
    Cost cost;
    std::uint32_t mask;
};

template<unsigned K>
void measure(int round, const Source& model, const Costs& g, const Index& index,
    const Frontier& truth)
{
    auto start = Clock::now();
    const Queue q(g, index);
    const auto work = split(q, Tile);
    const auto scheduled = Clock::now();
    const Lookup<K> lookup(model);
    const auto built = Clock::now();
    // Read one entry after the timer so the cost tables remain observable.
    static volatile Cost observation;
    observation = lookup.table.back();
    (void)observation;
    std::uint64_t states = 0;
    for (const auto& p : q.packets)
        states += p.states;
    if (round == -2) {
        Frontier result;
        for (auto slice : work) {
            const auto& p = q.packets[slice.packet];
            for (unsigned k = slice.first; k < std::min(slice.first + Tile, p.states); k++) {
                const auto m = q.mask(p, k);
                const auto plan = decode(m);
                auto value = lookup(m);
                if (value != g.value(plan))
                    throw std::logic_error("lookup score mismatch");
                result[p.volume].offer(value, plan);
            }
        }
        if (result != truth)
            throw std::logic_error("rank scheduling dropped a minimum or tie");
    }
    const auto schedule_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(scheduled - start).count();
    const auto lookup_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(built - scheduled).count();
    const auto upload = sizeof(q.ids) + q.packets.size() * sizeof(Packet) +
        work.size() * sizeof(Slice) + sizeof(Cost) * lookup.words;
    std::cout << round << " id" << K << ' ' << schedule_ns + lookup_ns << ' ' << q.packets.size()
              << ' ' << states << ' ' << work.size() << ' ' << upload << ' '
              << work.size() * sizeof(Winner) << '\n';
}

int main()
{
    omp_set_dynamic(0);
    const Source model(std::cin);
    auto g = model.fold();
    g.project();
    const Index index(g);
    const auto truth = solve(g, index, 1);
    std::mt19937 rng(70423);
    std::vector<unsigned> jobs = {1, 4, 3, 5, 6};
    for (int round = -2; round < 31; round++) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (auto t : jobs) {
            switch (t) {
            case 3:
                measure<3>(round, model, g, index, truth);
                break;
            case 5:
                measure<5>(round, model, g, index, truth);
                break;
            case 6:
                measure<6>(round, model, g, index, truth);
                break;
            default: {
                const auto start = Clock::now();
                const auto solutions = solve(g, index, t);
                const auto ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                        .count();
                if (solutions != truth)
                    throw std::logic_error("wrong CPU optimum");
                std::cout << round << " cpu" << t << ' ' << ns << " 0 0 0 0 0\n";
            }
            }
        }
    }
}
