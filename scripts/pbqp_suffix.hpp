#pragma once

#include "pbqp_groups.hpp"

namespace grouped {

// Reparameterize each surviving table once. Subtract the row minimum,
// then the residual column minimum. Transfer both into unary costs.
struct Suffix {
    Instance& g;
    std::array<std::vector<unsigned>, MaxGroups> order;
    std::array<std::vector<Cost>, MaxGroups + 1> dp;

    explicit Suffix(Instance& g)
        : g(g)
    {
        const auto n = g.groups.size();
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = i + 1; j < n; ++j) {
                auto& table = g.edges[i][j];
                auto& src = g.groups[i].options;
                auto& dst = g.groups[j].options;
                std::vector<Cost> cols(dst.size(), Inf);
                for (unsigned a = 0; a < src.size(); ++a) {
                    auto row = table.data.data() + a * dst.size();
                    const auto m = *std::min_element(row, row + dst.size());
                    src[a].unary += m;
                    for (unsigned b = 0; b < dst.size(); ++b) {
                        row[b] -= m;
                        cols[b] = std::min(cols[b], row[b]);
                    }
                }
                for (unsigned b = 0; b < dst.size(); ++b)
                    dst[b].unary += cols[b];
                for (unsigned a = 0; a < src.size(); ++a)
                    for (unsigned b = 0; b < dst.size(); ++b)
                        table.data[a * dst.size() + b] -= cols[b];
            }
        // Branch from the highest volume to the lowest. dp[i] uses
        // groups 0 through i-1, all remaining interactions are nonnegative.
        for (unsigned i = 0; i <= n; ++i)
            dp[i].assign(g.budgets, Inf);
        dp[0][0] = 0;
        for (unsigned i = 0; i < n; ++i) {
            const auto& group = g.groups[i];
            auto& indices = order[i];
            indices.resize(group.options.size());
            std::iota(indices.begin(), indices.end(), 0);
            std::stable_sort(indices.begin(), indices.end(), [&](unsigned a, unsigned b) {
                return group.options[a].unary < group.options[b].unary;
            });
            std::vector<Cost> minimum(1 + group.width * (MaxLevels - 1), Inf);
            for (const auto& opt : group.options) {
                auto& m = minimum[opt.budget / group.weight];
                m = std::min(m, opt.unary);
            }
            for (unsigned k = 0; k < minimum.size(); ++k) {
                if (minimum[k] == Inf)
                    continue;
                unsigned delta = k * group.weight;
                for (unsigned b = delta; b < g.budgets; ++b)
                    if (dp[i][b - delta] != Inf)
                        dp[i + 1][b] = std::min(dp[i + 1][b], minimum[k] + dp[i][b - delta]);
            }
        }
    }

    void visit(unsigned i, unsigned target, Cost cost, Plan& plan, Entry& best,
        std::uint64_t& probes) const
    {
        const auto& options = g.groups[i].options;
        for (unsigned a : order[i]) {
            const auto& candidate = options[a];
            if (candidate.budget > target)
                continue;
            const auto rest = target - candidate.budget;
            const auto suffix = dp[i][rest];
            if (suffix == Inf)
                continue;
            ++probes;
            Cost score = cost + candidate.unary;
            if (score + suffix > best.value)
                continue;
            for (unsigned j = i + 1; j < g.groups.size(); ++j)
                score += g.edges[i][j].at(a, plan[j]);
            if (score + suffix > best.value)
                continue;
            plan[i] = a;
            if (i)
                visit(i - 1, rest, score, plan, best, probes);
            else
                best.offer(score, plan);
        }
    }

    Curve solve(int threads, std::uint64_t& probes) const
    {
        Curve result(g.budgets);
        std::uint64_t visits = 0;
        int workers = 0;
#pragma omp parallel num_threads(threads) reduction(+ : visits)
        {
#pragma omp single
            workers = omp_get_num_threads();
#pragma omp for schedule(dynamic, 4)
            for (unsigned b = 0; b < g.budgets; ++b) {
                Plan plan{};
                visit(g.groups.size() - 1, b, 0, plan, result[b], visits);
            }
        }
        if (workers != threads)
            throw std::runtime_error("wrong team");
        probes = visits;
        return result;
    }
};

} // namespace grouped
