#pragma once

// Compare host preprocessing with complete host search on the same costs.
#include "pbqp_residual.hpp"
#include <tensor_inference_engine/pairwise_boxes.hpp>

namespace boxes = tensor_inference_engine::boxes;
using Clock = std::chrono::steady_clock;

struct Work {
    std::vector<Cost> words;
    std::vector<boxes::Tile> tiles;
    Frontier answers;
    std::uint64_t states = 0;
    unsigned remote = 0;

    void submit(unsigned budget, Box& box, const Shape& shape, unsigned threshold)
    {
        if (!shape.states)
            return;
        if (shape.states < threshold) {
            const auto local = box.enumerate();
            answers[budget].offer(local.cost, local.plan);
            return;
        }
        ++remote;
        states += shape.states;
        auto& d = box.domain;
        const auto start = words.size();
        for (auto& options : d) {
            std::sort(options.begin(), options.end());
            words.push_back(options.size());
        }
        words.push_back(budget);
        words.push_back(shape.words + boxes::header);
        for (unsigned i = 0; i < Groups; i++)
            for (auto a : d[i]) {
                words.push_back(a);
                words.push_back(box.g.unary[i][a]);
            }
        for (unsigned i = 0; i < Groups; i++)
            for (unsigned j = i + 1; j < Groups; j++)
                for (auto a : d[i])
                    for (auto b : d[j])
                        words.push_back(box.g.edges[i][j].at(a, b));
        if (words.size() - start != shape.words + boxes::header)
            throw std::logic_error("wrong packed length");
    }

    Work(const Costs& g, const Index& index, bool propagate, unsigned threshold, unsigned tile,
        bool refine = true)
    {
        const Solver solver{g, index};
        for (unsigned b = 0; b < Buckets; b++) {
            const auto& list = index.lists[b];
            const auto& first = list.front().start;
            answers[b] = refine ? solver.local(list.front()) : Entry{g.value(first), first};
            // Use one upper bound for the whole budget, independent of routing.
            const auto cap = answers[b].cost;
            for (const auto& h : list) {
                if (h.lower > cap)
                    break;
                Box box(g, index, h, cap);
                if (propagate)
                    box.propagate();
                submit(b, box, Shape(box.domain), threshold);
            }
        }
        tiles = boxes::partition(words, tile);
    }

    void merge(const std::vector<boxes::Minimum>& output)
    {
        if (output.size() != tiles.size())
            throw std::logic_error("missing tile result");
        for (std::size_t t = 0; t < tiles.size(); t++) {
            const auto* p = words.data() + tiles[t].offset;
            auto [cost, r] = output[t];
            if (r < tiles[t].first || r - tiles[t].first >= tiles[t].count)
                throw std::logic_error("bad local rank");
            Plan mask;
            for (int i = 3; i >= 0; i--) {
                mask[i] = r % p[i];
                r /= p[i];
            }
            unsigned offset = boxes::header;
            for (unsigned i = 0; i < 4; i++) {
                mask[i] = p[offset + 2 * mask[i]];
                offset += 2 * p[i];
            }
            answers[p[4]].offer(cost, mask);
        }
    }

    void host_check(const Frontier& truth)
    {
        std::vector<boxes::Minimum> values;
        for (auto tile : tiles) {
            boxes::Minimum winner{INT64_MAX, UINT32_MAX};
            for (unsigned i = 0; i < boxes::threads; i++) {
                const auto local = boxes::lane(words.data(), tile, i);
                if (local.precedes(winner))
                    winner = local;
            }
            values.push_back(winner);
        }
        merge(values);
        if (answers != truth)
            throw std::logic_error("host lane mismatch");
    }
};

inline Frontier solve(const Costs& g, const Index& index, unsigned threads)
{
    Solver solver{g, index};
    Frontier frontier;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (unsigned b = 0; b < Buckets; b++) {
        Stats stats;
        Entry seed;
        frontier[b] = solver.run(b, stats, seed, false);
    }
    return frontier;
}
