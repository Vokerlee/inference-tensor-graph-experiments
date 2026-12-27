#pragma once

#include "pbqp_frontier.hpp"

// Independent identity check. Visit each of the 2^Sites bit patterns once.
// No cost shifts, histogram sorting, descending updates or cutoffs.
Frontier enumerate(const Costs& g)
{
    std::array<Frontier, 4> partial;
#pragma omp parallel for schedule(static) num_threads(4)
    for (unsigned a = 0; a < (1u << Width[0]); a++) {
        auto& table = partial[omp_get_thread_num()];
        const auto ua = g.unary[0][a];
        const auto ba = Weight[0] * std::popcount(a);
        for (unsigned b = 0; b < (1u << Width[1]); b++) {
            const auto uab = ua + g.unary[1][b] + g.edges[0][1].at(a, b);
            const auto bab = ba + Weight[1] * std::popcount(b);
            std::array<Cost, (1u << Width[3])> add{};
            for (unsigned d = 0; d < (1u << Width[3]); d++)
                add[d] = g.unary[3][d] + g.edges[0][3].at(a, d) + g.edges[1][3].at(b, d);
            for (unsigned c = 0; c < (1u << Width[2]); c++) {
                const auto base =
                    uab + g.unary[2][c] + g.edges[0][2].at(a, c) + g.edges[1][2].at(b, c);
                const auto index = bab + Weight[2] * std::popcount(c);
                for (unsigned d = 0; d < (1u << Width[3]); d++)
                    table[index + Weight[3] * std::popcount(d)].offer(
                        base + add[d] + g.edges[2][3].at(c, d), {a, b, c, d}
                    );
            }
        }
    }
    Frontier out;
    for (const auto& part : partial)
        for (unsigned b = 0; b < Buckets; b++)
            out[b].offer(part[b].cost, part[b].plan);
    return out;
}

using Clock = std::chrono::steady_clock;

auto elapsed(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

void print(const Entry& e)
{
    std::cout << ' ' << e.cost;
    for (auto x : e.plan)
        std::cout << ' ' << x;
}
