// Count legal CUDA work decompositions on the host. No device timings.
#include "pbqp_residual.hpp"

int main()
{
    Source source(std::cin);
    auto g = source.fold();
    g.project();
    const Index index(g);
    const Solver solver{g, index};
    for (unsigned b = 0; b < Buckets; b++) {
        Stats stats;
        Entry seed;
        const auto verified = solver.run(b, stats, seed);
        for (unsigned refine = 0; refine < 2; refine++) {
            const auto& list = index.lists[b];
            const Cost upper = refine ? seed.cost : g.value(list.front().start);
            Entry best;
            for (const auto& h : list) {
                if (h.lower > upper)
                    break;
                Box box(g, index, h, upper);
                const Shape raw(box.domain);
                const auto passes = box.propagate();
                const Shape compact(box.domain);
                std::cout << b << ' ' << refine << ' ' << raw.states << ' ' << raw.words << ' '
                          << raw.free << ' ' << compact.states << ' ' << compact.words << ' '
                          << compact.free << ' ' << passes << '\n';
                // Check the reduced boxes by explicit enumeration. Empty
                // boxes represent discarded count tuples.
                if (compact.states) {
                    const auto e = box.enumerate();
                    best.offer(e.cost, e.plan);
                }
            }
            if (best != verified)
                throw std::logic_error("filter discarded an optimum or its first tied witness");
        }
    }
}
