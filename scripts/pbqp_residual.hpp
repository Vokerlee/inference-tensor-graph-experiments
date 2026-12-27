#pragma once

#include "pbqp_frontier.hpp"

using Domains = std::array<std::vector<unsigned>, Groups>;

struct Shape {
    std::uint64_t states = 1, words = 0;
    unsigned free = 0;

    explicit Shape(const Domains& domains)
    {
        for (unsigned i = 0; i < Groups; i++) {
            const auto m = domains[i].size();
            states *= m;
            // Each active option carries its original id and projected cost.
            words += 2 * m;
            free += m > 1;
            for (unsigned j = 0; j < i; j++)
                words += m * domains[j].size();
        }
    }
};

struct Box {
    const Costs& g;
    Domains domain;
    Plan first;
    Cost gap;

    Box(const Costs& g, const Index& index, const Histogram& h, Cost upper)
        : g(g)
        , first(h.start)
        , gap(upper - h.lower)
    {
        for (unsigned i = 0; i < Groups; i++)
            for (auto a : index.order[i][h.k[i]]) {
                if (delta(i, a) > gap)
                    break;
                domain[i].push_back(a);
            }
    }

    Cost delta(unsigned i, unsigned a) const { return g.unary[i][a] - g.unary[i][first[i]]; }

    // Fix one option, pay the best compatible unary plus edge at each
    // other vertex. All unexamined edges are nonnegative.
    bool possible(unsigned i, unsigned a) const
    {
        Cost used = delta(i, a);
        for (unsigned j = 0; j < Groups; j++) {
            if (i == j)
                continue;
            Cost best = Infinity;
            for (auto b : domain[j]) {
                const auto u = delta(j, b);
                if (u >= best || u > gap - used)
                    break;
                const auto pair = i < j ? g.edges[i][j].at(a, b) : g.edges[j][i].at(b, a);
                best = std::min(best, u + pair);
            }
            if (best > gap - used)
                return false;
            used += best;
        }
        return true;
    }

    unsigned propagate()
    {
        for (unsigned pass = 1;; pass++) {
            bool changed = false;
            for (unsigned i = 0; i < Groups; i++) {
                changed |=
                    std::erase_if(domain[i], [&](unsigned a) { return !possible(i, a); }) != 0;
                if (domain[i].empty())
                    return pass;
            }
            if (!changed)
                return pass;
        }
    }

    Entry enumerate() const
    {
        Entry best;
        for (auto a : domain[0])
            for (auto b : domain[1])
                for (auto c : domain[2])
                    for (auto d : domain[3]) {
                        Plan p{a, b, c, d};
                        best.offer(g.value(p), p);
                    }
        return best;
    }
};
