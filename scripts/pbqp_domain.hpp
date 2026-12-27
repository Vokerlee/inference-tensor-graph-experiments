#pragma once

#include "pbqp_frontier.hpp"

// For a fixed local mask, maximize the cost of one exchange over all
// external bits. A negative maximum eliminates the mask at every budget.
// Never break a cost tie, so even the lexicographic optimum is preserved.
struct Domain {
    std::array<std::vector<unsigned>, Groups> masks;
    std::uint64_t tests = 0;

    Cost coefficient(const Source& q, unsigned i, unsigned j) const
    {
        return q.sums[std::min(i, j)][std::max(i, j)];
    }

    explicit Domain(const Source& q, bool condition, bool implications = false)
    {
        for (unsigned g = 0; g < Groups; ++g) {
            const unsigned start = start_site(g);
            const unsigned end = start + Width[g];

            struct Exchange {
                unsigned from, to;
                Cost upper;
                std::array<Cost, 9> local{};
            };

            std::vector<Exchange> candidates;
            std::array<unsigned, 9> requires_mask{};
            for (unsigned i = start; i < end; ++i)
                for (unsigned j = start; j < end; ++j) {
                    if (i == j)
                        continue;
                    Exchange move{1u << (i - start), 1u << (j - start),
                        q.sums[j][j] - q.sums[i][i]};
                    for (unsigned t = 0; t < Sites; ++t) {
                        if (t == i || t == j)
                            continue;
                        const Cost delta = coefficient(q, j, t) - coefficient(q, i, t);
                        if (condition && start <= t && t < end)
                            move.local[t - start] = delta;
                        else
                            move.upper += std::max(Cost{0}, delta);
                    }
                    if (implications) {
                        auto upper = move.upper;
                        for (auto v : move.local)
                            upper += std::max(Cost{0}, v);
                        if (upper < 0)
                            requires_mask[i - start] |= move.to;
                    }
                    if (condition || move.upper < 0)
                        candidates.push_back(move);
                }
            const auto dominated = [&](unsigned a) {
                for (const auto& m : candidates) {
                    if (!(a & m.from) || (a & m.to))
                        continue;
                    ++tests;
                    auto bound = m.upper;
                    if (condition)
                        for (auto rest = a; rest; rest &= rest - 1)
                            bound += m.local[std::countr_zero(rest)];
                    if (bound < 0)
                        return true;
                }
                return false;
            };
            std::array<unsigned, 512> required{};
            for (unsigned a = 0; a < (1u << Width[g]); ++a) {
                if (implications && a) {
                    required[a] = required[a & (a - 1)] | requires_mask[std::countr_zero(a)];
                    if (required[a] & ~a)
                        continue;
                }
                if ((implications && !condition) || !dominated(a))
                    masks[g].push_back(a);
            }
        }
    }

    Costs fold(const Source& q) const
    {
        Costs g;
        for (unsigned i = 0; i < Groups; ++i) {
            for (auto mask : masks[i]) {
                Cost unary = 0;
                for (auto a = mask; a; a &= a - 1) {
                    auto p = start_site(i) + std::countr_zero(a);
                    unary += q.sums[p][p];
                    for (auto b = a & (a - 1); b; b &= b - 1)
                        unary += q.sums[p][start_site(i) + std::countr_zero(b)];
                }
                g.unary[i].push_back(unary);
            }
            for (unsigned j = i + 1; j < Groups; ++j) {
                auto& edge = g.edges[i][j];
                edge.cols = masks[j].size();
                edge.table.reserve(masks[i].size() * edge.cols);
                for (auto left : masks[i]) {
                    std::array<Cost, 9> cross{};
                    for (auto a = left; a; a &= a - 1) {
                        const auto p = start_site(i) + std::countr_zero(a);
                        for (unsigned k = 0; k < Width[j]; ++k)
                            cross[k] += q.sums[p][start_site(j) + k];
                    }
                    for (auto right : masks[j]) {
                        Cost value = 0;
                        for (auto b = right; b; b &= b - 1)
                            value += cross[std::countr_zero(b)];
                        edge.table.push_back(value);
                    }
                }
            }
        }
        return g;
    }

    void restore(Frontier& result) const
    {
        for (auto& entry : result)
            for (unsigned i = 0; i < Groups; ++i)
                entry.plan[i] = masks[i].at(entry.plan[i]);
    }
};
