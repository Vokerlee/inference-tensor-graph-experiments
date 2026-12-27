// End-to-end planning on 33 consecutive layers. Only the 64 rows
// within a layer can be processed simultaneously in a live export.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <tensor_inference_engine/binary_quadratic_block.hpp>
#include <vector>

namespace {

constexpr int Taps = 9, Rows = 64, Budget = 92, Count = 33;
using Block = tensor_inference_engine::BinaryQuadraticBlock<Taps>;
using Cost = Block::Cost;
using Layer = std::array<Block, Rows>;
using Curve = Block::Result;
using Table = std::array<Curve, Rows>;
using Clock = std::chrono::steady_clock;

struct Solution {
    std::array<unsigned, Rows> masks{};
    Cost cost{};
    unsigned size{}, nodes{};
    bool coupled{};
};

// Exhaust the domain with a recurrence. Reuse the score of the prefix
// ending before the highest selected bit, including its interactions.
Curve scan(const Block& block)
{
    std::array<Cost, 1 << Taps> values;
    values[0] = 0;
    Curve curve{};
    for (unsigned bit = 0; bit < Taps; ++bit) {
        const unsigned flag = 1u << bit;
        std::array<Cost, 1 << (Taps - 1)> extra;
        extra[0] = block.unary[bit];
        for (unsigned prior = 0; prior < flag; ++prior) {
            if (prior)
                extra[prior] =
                    extra[prior & (prior - 1)] + block.pair[std::countr_zero(prior)][bit];
            const unsigned mask = flag + prior;
            const auto used = std::popcount(mask);
            values[mask] = values[prior] + extra[prior];
            const Block::Choice candidate{values[mask], mask};
            if (candidate.better(curve.best[used]))
                curve.best[used] = candidate;
        }
    }
    curve.visited = 1u << Taps;
    for (unsigned i = 1; i <= Taps; ++i)
        if (curve.best[i - 1].better(curve.best[i]))
            curve.best[i] = curve.best[i - 1];
    return curve;
}

void join(const Table& table, Solution& result, bool force)
{
    for (int i = 0; i < Rows; ++i) {
        const auto best = table[i].best[Taps];
        result.masks[i] = best.mask;
        result.cost += best.cost;
        result.size += std::popcount(best.mask);
        result.nodes += table[i].visited;
    }
    result.coupled = result.size > Budget;
    if (!result.coupled && !force)
        return;

    // Each row may use less than its capacity, so reserve the actual
    // popcount of the selected mask when backtracking.
    std::array<Cost, Budget + 1> dp{};
    std::array<std::array<unsigned short, Budget + 1>, Rows> back;
    for (int i = 0; i < Rows; ++i) {
        for (int b = Budget; b >= 0; --b) {
            Cost best = dp[b];
            unsigned mask = 0;
            for (int k = 1; k <= std::min(b, Taps); ++k) {
                const auto row = table[i].best[k];
                if (std::popcount(row.mask) != k)
                    continue;
                const Cost x = dp[b - k] + row.cost;
                if (x < best) {
                    best = x;
                    mask = row.mask;
                }
            }
            dp[b] = best;
            back[i][b] = static_cast<unsigned short>(mask);
        }
    }
    int left = Budget;
    for (int i = Rows - 1; i >= 0; --i) {
        result.masks[i] = back[i][left];
        left -= std::popcount(result.masks[i]);
    }
    result.size = Budget - left;
    result.cost = dp[Budget];
}

struct Plan {
    bool prune, force;
    int threads;
};

std::array<Solution, Count> solve(const std::vector<Layer>& graph, Plan plan)
{
    std::array<Solution, Count> out{};
    for (int l = 0; l < Count; ++l) {
        Table table;
#pragma omp parallel for schedule(static) num_threads(plan.threads) if (plan.threads > 1)
        for (int r = 0; r < Rows; ++r) {
            const auto& row = graph[l][r];
            table[r] = plan.prune ? row.minimize() : scan(row);
        }
        join(table, out[l], plan.force);
    }
    return out;
}

void read(Cost& value)
{
    if (!(std::cin >> value) || value < -1000000000000000LL || value > 1000000000000000LL)
        throw std::invalid_argument("invalid or unbounded input");
}

} // namespace

int main()
{
    std::vector<Layer> graph(Count);
    for (auto& layer : graph)
        for (auto& row : layer) {
            for (auto& u : row.unary)
                read(u);
            for (int i = 0; i < Taps; ++i)
                for (int j = i + 1; j < Taps; ++j)
                    read(row.pair[i][j]);
        }
    std::string tail;
    if (std::cin >> tail)
        throw std::invalid_argument("extra rows");
    omp_set_dynamic(0);
    const auto reference = solve(graph, {false, true, 1});
    std::array<Plan, 6> plans{
        {{false, true, 4}, {false, false, 4}, {true, true, 4}, {true, false, 4}, {false, false, 1},
         {true, false, 1}}
    };
    std::mt19937 gen(7651);
    for (int round = -1; round < 31; ++round) {
        std::shuffle(plans.begin(), plans.end(), gen);
        for (auto plan : plans) {
            const auto begin = Clock::now();
            const auto out = solve(graph, plan);
            const auto ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
            for (int l = 0; l < Count; ++l) {
                const auto& row = out[l];
                if (row.cost != reference[l].cost || row.size > Budget)
                    throw std::logic_error("wrong objective");
                if (round < 0 && plan.prune && !plan.force && plan.threads == 4) {
                    std::cout << "plan " << l << " " << row.cost << " " << row.nodes << " "
                              << row.coupled;
                    for (auto mask : row.masks)
                        std::cout << " " << mask;
                    std::cout << "\n";
                }
            }
            if (round >= 0)
                std::cout << "ns " << round << " " << plan.prune << " " << plan.force << " "
                          << plan.threads << " " << ns << "\n";
        }
    }
}
