#pragma once

#include "pbqp_groups.hpp"

namespace grouped {

// Reparameterize each surviving table once. Subtract the row minimum,
// then the residual column minimum. Transfer both into unary costs.
struct Suffix {
    Instance& g;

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
        for (auto& v : dp)
            v.assign(g.budgets, Inf);
        index();
    }

    // For a fixed residual volume, reject infeasible choices by construction.
    // The final two groups include their exact mutual table in the bound.
    struct Branch {
        Cost lower;
        unsigned option;
    };

    using List = std::vector<Branch>;
    std::array<std::vector<List>, MaxGroups> rows;

    static constexpr auto cheaper = [](const Branch& a, const Branch& b) {
        return a.lower < b.lower || (a.lower == b.lower && a.option < b.option);
    };

    void index()
    {
        dp[0][0] = 0;
        unsigned maxVolume = 0;
        std::vector<std::vector<Cost>> tail;
        for (unsigned i = 0; i < g.groups.size(); ++i) {
            const auto& group = g.groups[i];
            unsigned extent = 0;
            for (const auto& opt : group.options)
                extent = std::max(extent, opt.budget);
            rows[i].resize(maxVolume + extent + 1);
            if (i == 1) {
                tail.resize(group.options.size(), std::vector<Cost>(maxVolume + 1, Inf));
                for (unsigned b = 0; b < group.options.size(); ++b)
                    for (unsigned a = 0; a < g.groups[0].options.size(); ++a) {
                        auto& opt = g.groups[0].options[a];
                        auto& best = tail[b][opt.budget];
                        best = std::min(best, opt.unary + g.edges[0][1].at(a, b));
                    }
            }
            for (unsigned a = 0; a < group.options.size(); ++a) {
                const auto& opt = group.options[a];
                for (unsigned b = 0; b <= maxVolume; ++b) {
                    const auto previous = i == 1 ? tail[a][b] : dp[i][b];
                    if (previous != Inf)
                        rows[i][opt.budget + b].push_back({previous + opt.unary, a});
                }
            }
            maxVolume += extent;
            for (unsigned b = 0; b <= maxVolume; ++b) {
                auto& row = rows[i][b];
                if (row.empty())
                    continue;
                std::sort(row.begin(), row.end(), cheaper);
                dp[i + 1][b] = row.front().lower;
            }
        }
    }

    template <class Finish>
    void visit(unsigned i, unsigned target, Cost cost, Plan& plan, Entry& best,
        std::uint64_t& probes, const Finish& finish) const
    {
        for (const auto& branch : rows[i][target]) {
            ++probes;
            Cost lower = cost + branch.lower;
            if (lower > best.value)
                break;
            const auto a = branch.option;
            const auto& chosen = g.groups[i].options[a];
            Cost added = 0;
            for (unsigned j = i + 1; j < g.groups.size(); ++j)
                added += g.edges[i][j].at(a, plan[j]);
            if (lower + added > best.value)
                continue;
            plan[i] = a;
            const auto next = cost + chosen.unary + added;
            if (i)
                visit(i - 1, target - chosen.budget, next, plan, best, probes, finish);
            else
                finish(next, plan, best, probes);
        }
    }

    struct Accept {
        void operator()(Cost value, const Plan& plan, Entry& best, std::uint64_t&) const
        {
            best.offer(value, plan);
        }
    };

    template <class Finish = Accept>
    Curve solve(int threads, std::uint64_t& probes, const Finish& finish = {}) const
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
                visit(g.groups.size() - 1, b, 0, plan, result[b], visits, finish);
            }
        }
        if (workers != threads)
            throw std::runtime_error("wrong team");
        probes = visits;
        return result;
    }
};

} // namespace grouped
