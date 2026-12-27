// Exact minimax path from a specified assignment to any cheaper assignment.
// A verified path supplied by the caller bounds the search from above.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <queue>
#include <tuple>
#include <vector>

namespace {

constexpr int N = 9;
constexpr int Size = 387420489;
using Cost = std::int64_t;
using Labels = std::array<int, N>;
using Table = std::array<Cost, N>;
using Fields = std::array<Table, N>;
using Vertex = std::tuple<Cost, int, int>;
constexpr Labels Place = {1, 9, 81, 729, 6561, 59049, 531441, 4782969, 43046721};

struct Problem {
    Fields unary{};
    std::array<std::array<Fields, N>, N> link{};

    Cost evaluate(const Labels& x) const
    {
        Cost sum = 0;
        for (int i = 0; i < N; ++i) {
            sum += unary[i][x[i]];
            for (int j = i + 1; j < N; ++j)
                sum += link[i][j][x[i]][x[j]];
        }
        return sum;
    }

    Fields shifts(const Labels& x) const
    {
        Fields f = unary;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j)
                for (int a = 0; a < N; ++a)
                    f[i][a] += link[j][i][x[j]][a];
            Cost old = f[i][x[i]];
            for (Cost& v : f[i])
                v -= old;
        }
        return f;
    }
};

Labels decode(int id)
{
    Labels x;
    for (auto& i : x) {
        i = id % N;
        id /= N;
    }
    return x;
}

void solve(const Problem& problem, int start, int radius, Cost upper)
{
    std::vector<std::uint64_t> seen((Size + 63) / 64);
    std::priority_queue<Vertex, std::vector<Vertex>, std::greater<>> frontier;
    std::vector<std::pair<int, int>> history;
    Cost initial = problem.evaluate(decode(start)), peak = initial;
    frontier.emplace(initial, start, -1);
    seen[start / 64] |= 1ULL << (start % 64);
    while (!frontier.empty()) {
        auto [value, id, parent] = frontier.top();
        frontier.pop();
        peak = std::max(peak, value);
        int pred = static_cast<int>(history.size());
        history.emplace_back(id, parent);
        if (value < initial) {
            std::cout << "path " << peak << ' ' << pred;
            for (int k = pred; k >= 0; k = history[k].second)
                std::cout << ' ' << history[k].first;
            std::cout << '\n';
            return;
        }
        if (history.size() >= 500000 || frontier.size() >= 4000000) {
            std::cout << "limit " << peak << ' ' << pred << '\n';
            return;
        }
        auto push = [&](int v, Cost c) {
            auto& word = seen[v / 64];
            auto bit = 1ULL << (v % 64);
            if (!(word & bit) && c < upper)
                frontier.emplace(c, v, pred);
            word |= bit;
        };
        auto x = decode(id);
        const auto delta = problem.shifts(x);
        for (int i = 0; i < N; ++i)
            for (int a = 0; a < N; ++a) {
                if (a == x[i])
                    continue;
                int next = id + (a - x[i]) * Place[i];
                Cost one = value + delta[i][a];
                push(next, one);
                if (radius == 1)
                    continue;
                for (int j = i + 1; j < N; ++j) {
                    auto& e = problem.link[i][j];
                    Cost fixed = one - e[a][x[j]] + e[x[i]][x[j]];
                    for (int b = 0; b < N; ++b)
                        if (b != x[j])
                            push(next + (b - x[j]) * Place[j],
                                fixed + delta[j][b] + e[a][b] - e[x[i]][b]);
                }
            }
    }
    std::cout << "cut " << upper << ' ' << history.size() << '\n';
}

} // namespace

int main()
{
    Problem p;
    int start, radius;
    Cost upper;
    if (!(std::cin >> start >> radius >> upper) || start < 0 || start >= Size ||
        (radius != 1 && radius != 2))
        return 1;
    auto read = [](Cost& c) {
        return (std::cin >> c) && c > -100000000000000LL && c < 100000000000000LL;
    };
    for (auto& r : p.unary)
        for (auto& c : r)
            if (!read(c))
                return 1;
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j)
            for (int a = 0; a < N; ++a)
                for (int b = 0; b < N; ++b) {
                    if (!read(p.link[i][j][a][b]))
                        return 1;
                    p.link[j][i][b][a] = p.link[i][j][a][b];
                }
    solve(p, start, radius, upper);
}
