#pragma once
#include "pbqp_frontier.hpp"
#include <tensor_inference_engine/indexed_factors.hpp>

// Four contiguous subsequences of a shared table of sorted option IDs.
using Packet = tensor_inference_engine::boxes::Packet;
using Slice = tensor_inference_engine::boxes::Slice;

struct Queue {
    std::array<std::uint16_t, 1544> ids{};
    std::vector<Packet> packets;

    Queue(const Costs& g, const Index& index)
    {
        std::array<std::array<unsigned, 10>, 4> starts{};
        unsigned next = 0;
        for (unsigned i = 0; i < Groups; i++)
            for (unsigned k = 0; k <= Width[i]; k++) {
                starts[i][k] = next;
                for (auto option : index.order[i][k])
                    ids[next++] = option;
            }
        if (next != ids.size())
            throw std::logic_error("wrong domain layout");
        packets.reserve(Buckets * 2);
        for (unsigned b = 0; b < Buckets; b++) {
            const auto& list = index.lists[b];
            // Use an inexpensive starting allocation and keep the cutoff
            // fixed throughout a batch, so packets can run in any order.
            const auto upper = g.value(list.front().start);
            for (const auto& h : list) {
                if (h.lower > upper)
                    break;
                Packet p{};
                p.states = 1;
                p.tag = b;
                for (unsigned i = 0; i < Groups; i++) {
                    p.begin[i] = starts[i][h.k[i]];
                    const auto threshold = upper - h.lower + g.unary[i][h.start[i]];
                    const auto& row = index.order[i][h.k[i]];
                    const auto pos = std::upper_bound(row.begin(), row.end(), threshold,
                        [&](Cost value, unsigned a) { return value < g.unary[i][a]; });
                    p.extent[i] = pos - row.begin();
                    p.states *= p.extent[i];
                }
                packets.push_back(p);
            }
        }
    }

    std::uint32_t mask(const Packet& p, unsigned rank) const
    {
        std::uint32_t result = 0;
        for (unsigned i = 0; i < 4; i++) {
            const auto a = ids[p.begin[i] + rank % p.extent[i]];
            result |= static_cast<unsigned>(a) << (9 * i);
            rank /= p.extent[i];
        }
        return result;
    }
};

// The execution format need not use the same cuts as the search index.
// For k sites per chunk, store a table for each chunk or pair of chunks.
template<unsigned K>
struct Lookup {
    static_assert(Sites % K == 0);
    static constexpr unsigned chunks = Sites / K, size = 1u << K;
    static constexpr unsigned words = chunks * size + chunks * (chunks - 1) / 2 * size * size;
    std::vector<Cost> table;

    explicit Lookup(const Source& model)
        : table(words, 0)
    {
        auto* p = table.data();
        for (unsigned i = 0; i < chunks; i++, p += size)
            for (unsigned a = 1; a < size; a++) {
                const auto k = i * K + std::countr_zero(a);
                const auto prev = a & (a - 1);
                p[a] = p[prev] + model.sums[k][k];
                for (auto rest = prev; rest; rest &= rest - 1)
                    p[a] += model.sums[k][i * K + std::countr_zero(rest)];
            }
        for (unsigned i = 0; i < chunks; i++)
            for (unsigned j = i + 1; j < chunks; j++, p += size * size)
                for (unsigned a = 1; a < size; a++) {
                    const auto k = i * K + std::countr_zero(a);
                    const auto prev = a & (a - 1);
                    for (unsigned b = 1; b < size; b++)
                        p[a * size + b] = prev ? p[prev * size + b] + p[(a ^ prev) * size + b]
                                               : p[a * size + (b & (b - 1))] +
                                model.sums[k][j * K + std::countr_zero(b)];
                }
    }

    Cost operator()(std::uint32_t mask) const
    {
        std::array<unsigned, chunks> ids{};
        for (unsigned i = 0; i < chunks; i++)
            ids[i] = (mask >> (i * K)) & (size - 1);
        Cost value = 0;
        auto* p = table.data();
        for (unsigned i = 0; i < chunks; i++, p += size)
            value += p[ids[i]];
        for (unsigned i = 0; i < chunks; i++)
            for (unsigned j = i + 1; j < chunks; j++, p += size * size)
                value += p[ids[i] * size + ids[j]];
        return value;
    }
};

inline Plan decode(std::uint32_t m)
{
    return {m & 511u, (m >> 9) & 511u, (m >> 18) & 511u, m >> 27};
}

inline std::vector<Slice> split(const Queue& q, unsigned limit)
{
    std::vector<Slice> ranges;
    ranges.reserve(4096);
    for (unsigned j = 0; j < q.packets.size(); j++)
        for (unsigned i = 0; i < q.packets[j].states; i += limit)
            ranges.push_back({j, i});
    return ranges;
}
