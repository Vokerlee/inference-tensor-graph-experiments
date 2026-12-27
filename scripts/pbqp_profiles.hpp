#pragma once

#include "pbqp_suffix.hpp"

namespace grouped {

// A coarse option identifies only the saving of a group. Its unary term
// and each incident table entry may attain their minima on different masks.
struct Profiles {
    const Instance& full;
    Instance coarse;
    std::array<std::vector<std::vector<unsigned>>, MaxGroups> options;
    std::array<std::vector<Cost>, MaxGroups> minima;
    std::array<std::array<Table, MaxGroups>, MaxGroups> column;
    std::array<std::array<Table, MaxGroups>, MaxGroups> floor;

    explicit Profiles(const Instance& g)
        : full(g)
        , coarse(g.budgets, g.groups)
    {
        for (unsigned i = 0; i < g.groups.size(); ++i) {
            const auto& group = g.groups[i];
            const auto& domain = group.options;
            auto& reduced = coarse.groups[i].options;
            reduced.clear();
            const auto largest = std::max_element(domain.begin(), domain.end(),
                [](const auto& a, const auto& b) { return a.budget < b.budget; });
            const auto count = largest->budget / group.weight + 1;
            options[i].resize(count);
            for (unsigned x = 0; x < domain.size(); ++x)
                options[i][domain[x].budget / group.weight].push_back(x);
            for (auto& bucket : options[i]) {
                if (bucket.empty())
                    throw std::logic_error("unreachable local volume");
                std::sort(bucket.begin(), bucket.end(), [&](auto a, auto b) {
                    const auto u = domain[a].unary;
                    const auto v = domain[b].unary;
                    return u < v || (u == v && a < b);
                });
                reduced.push_back(domain[bucket.front()]);
                minima[i].push_back(reduced.back().unary);
            }
        }
        for (unsigned i = 0; i < g.groups.size(); ++i)
            for (unsigned j = i + 1; j < g.groups.size(); ++j)
                project(i, j);
    }

    void project(unsigned i, unsigned j)
    {
        const auto& edge = full.edges[i][j];
        auto& cols = column[i][j];
        cols.cols = edge.cols;
        cols.data.assign(options[i].size() * cols.cols, Inf);
        auto& bound = floor[i][j];
        bound.cols = options[j].size();
        bound.data.assign(options[i].size() * bound.cols, Inf);
        for (unsigned a = 0; a < options[i].size(); ++a) {
            auto* target = cols.data.data() + a * cols.cols;
            for (unsigned x : options[i][a]) {
                const auto* row = edge.data.data() + x * edge.cols;
                for (unsigned y = 0; y < edge.cols; ++y)
                    target[y] = std::min(target[y], row[y]);
            }
            for (unsigned b = 0; b < options[j].size(); ++b) {
                auto& v = bound.data[a * bound.cols + b];
                for (unsigned y : options[j][b])
                    v = std::min(v, target[y]);
            }
        }
        // Suffix transfers row and column minima into the coarse unary costs.
        // Retain the pre-transfer table for differences during refinement.
        coarse.edges[i][j] = bound;
    }

    // The projected cost is valid only as a lower bound. Never offer it
    // directly to the incumbent. Each step restores the unary cost,
    // completes the interactions to known options and tightens the rest.
    void refine(unsigned i, Cost lower, const Plan& volume, Plan& plan, Entry& best,
        std::uint64_t& probes) const
    {
        const auto a = volume[i];
        for (unsigned x : options[i][a]) {
            ++probes;
            Cost score = lower + full.groups[i].options[x].unary - minima[i][a];
            if (score > best.value)
                break;
            for (unsigned j = i + 1; j < full.groups.size(); ++j)
                score += full.edges[i][j].at(x, plan[j]) - column[i][j].at(a, plan[j]);
            if (score > best.value)
                continue;
            for (unsigned j = 0; j < i; ++j)
                score += column[j][i].at(volume[j], x) - floor[j][i].at(volume[j], a);
            if (score > best.value)
                continue;
            plan[i] = x;
            if (i)
                refine(i - 1, score, volume, plan, best, probes);
            else
                best.offer(score, plan);
        }
    }

    void operator()(Cost lower, const Plan& volume, Entry& best, std::uint64_t& probes) const
    {
        Plan plan { };
        refine(full.groups.size() - 1, lower, volume, plan, best, probes);
    }
};

} // namespace grouped
