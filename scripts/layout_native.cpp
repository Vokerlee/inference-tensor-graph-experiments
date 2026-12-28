// Benchmark only kernel decisions. Each timed method materializes the same
// number of labels. Full graph timings are supplied by layout_replay.py.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using Cost = std::int64_t;
using Byte = std::uint8_t;
using Word = std::array<Byte, 16>;
constexpr Cost missing = (Cost{1} << 54);
struct Edge {
    Cost time;
    int kernel;
};
using Pair = std::array<Edge, 2>;
using Row = std::array<Pair, 2>;

struct Problem {
    int n, size, initial, h;
    Cost tail[2];
    std::vector<std::uint16_t> roots, nodes;
    std::vector<Byte> dense;
    std::vector<Row> prices;
    int offsets[16]{}, length[16]{};

    int load()
    {
        int count, bytes, samples;
        std::cin >> n >> size >> initial >> h >> count >> bytes >> samples >> tail[0] >> tail[1];
        assert(std::cin && n > 0 && n <= 16 && (size == 4 || size == 8) && h >= 0 && h <= 3);
        roots.resize(2*n*size);
        nodes.resize(count*size);
        dense.resize(bytes);
        for (auto& x : roots)
            std::cin >> x;
        for (auto& x : nodes)
            std::cin >> x;
        for (auto& x : dense) {
            unsigned k;
            std::cin >> k;
            x = k;
        }
        prices.resize(n*size);
        int start = 0;
        for (int i = 0; i < n; ++i) {
            offsets[i] = start;
            length[i] = std::min(h+1, n-i);
            int per = 1;
            for (int j = 0; j < length[i]; ++j)
                per *= size;
            start += 2*per;
            for (int p = 0; p < 2; ++p)
                for (int m = 0; m < size; ++m)
                    for (auto& e : prices[i*size+m][p]) {
                        std::cin >> e.time >> e.kernel;
                        if (e.time < 0)
                            e.time = missing;
                    }
        }
        assert(start == bytes && std::cin);
        return samples;
    }

    void compact(const Word& masks, Word& path) const
    {
        int p = initial;
        for (int i = 0; i < n; ++i) {
            int q = roots[(2*i+p)*size+masks[i]], j = i;
            while (q >= 128)
                q = nodes[(q-128)*size+masks[++j]];
            path[i] = q >> 1;
            p = q & 1;
        }
    }

    void flat(const Word& masks, Word& path) const
    {
        int p = initial;
        for (int i = 0; i < n; ++i) {
            int x = p;
            for (int j = 0; j < length[i]; ++j)
                x = x*size+masks[i+j];
            int q = dense[offsets[i]+x];
            path[i] = q >> 1;
            p = q & 1;
        }
    }

    Cost full(const Word& masks, Word& path) const
    {
        Cost u = tail[0], v = tail[1];
        int choice[16][2];
        for (int i = n-1; i >= 0; --i) {
            const Row& e = prices[i*size+masks[i]];
            Cost a = e[0][0].time+u, b = e[0][1].time+v;
            Cost c = e[1][0].time+u, d = e[1][1].time+v;
            choice[i][0] = 2*e[0][b < a].kernel + (b < a);
            choice[i][1] = 2*e[1][d < c].kernel + (d < c);
            u = std::min(a, b);
            v = std::min(c, d);
        }
        int p = initial;
        for (int i = 0; i < n; ++i) {
            int q = choice[i][p];
            p = q & 1;
            path[i] = q >> 1;
        }
        return initial ? v : u;
    }

    Cost price(const Word& masks, const Word& path) const
    {
        int p = initial;
        Cost total = 0;
        for (int i = 0; i < n; ++i) {
            const auto& row = prices[i*size+masks[i]][p];
            p = (row[0].time == missing || row[0].kernel != path[i]);
            assert(row[p].time < missing && row[p].kernel == path[i]);
            total += row[p].time;
        }
        return total+tail[p];
    }
};

int main()
{
    Problem model{};
    int count = model.load();
    std::vector<Word> words(count), paths(count);
    for (auto& w : words) {
        Word expected{}, a{}, b{}, c{};
        for (auto* data : {&w, &expected})
            for (int j = 0; j < model.n; ++j) {
                unsigned k;
                std::cin >> k;
                (*data)[j] = k;
            }
        Cost target;
        std::cin >> target;
        assert(std::cin);
        model.compact(w, a);
        model.flat(w, b);
        assert(a == expected && b == expected);
        assert(model.full(w, c) == target);
        assert(model.price(w, a) == target && model.price(w, c) == target);
    }
    using Clock = std::chrono::steady_clock;
    std::array<int, 3> order{0, 1, 2};
    std::mt19937 rng(7743);
    std::cout << "round,method,elapsed_ns,sum\n";
    for (int r = -5; r < 31; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int id : order) {
            const auto start = Clock::now();
            if (id == 0) {
                for (int k = 0; k < count; ++k)
                    model.full(words[k], paths[k]);
            } else if (id == 1) {
                for (int k = 0; k < count; ++k)
                    model.flat(words[k], paths[k]);
            } else {
                for (int k = 0; k < count; ++k)
                    model.compact(words[k], paths[k]);
            }
            const auto duration = Clock::now()-start;
            unsigned sum = 0;
            for (const auto& path : paths)
                for (int i = 0; i < model.n; ++i)
                    sum = 31*sum + path[i];
            if (r >= 0)
                std::cout << r << ',' << id << ','
                          << std::chrono::duration_cast<std::chrono::nanoseconds>(duration).count()
                          << ',' << sum << '\n';
        }
    }
}
