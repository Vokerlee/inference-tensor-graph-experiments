// Standalone verifier. Group ids, local costs and edge rectangles arrive as
// little-endian 64-bit integers. No production search or pruning code is linked.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using Cost = std::int64_t;
constexpr Cost Infinity = std::numeric_limits<Cost>::max() / 4;
constexpr int Limit = 6;
static_assert(std::endian::native == std::endian::little);

Cost read(Cost low, Cost high)
{
    Cost x;
    if (!std::cin.read(reinterpret_cast<char*>(&x), sizeof(x)) || x < low || x > high)
        throw std::invalid_argument("invalid verification data");
    return x;
}

struct Group {
    int weight;
    std::vector<int> counts;
    std::vector<Cost> cost;
    std::vector<std::vector<int>> byCount;
    std::vector<Cost> minima;

    void load()
    {
        const int n = read(1, 2048);
        weight = read(1, 256);
        for (int i = 0; i < n; ++i)
            counts.push_back(read(0, 18));
        byCount.resize(1 + *std::max_element(counts.begin(), counts.end()));
        for (int i = 0; i < n; ++i) {
            cost.push_back(read(-45000000000000LL, 45000000000000LL));
            byCount[counts[i]].push_back(i);
        }
        for (auto& bucket : byCount) {
            if (bucket.empty())
                throw std::invalid_argument("empty local volume");
            std::sort(bucket.begin(), bucket.end(),
                [&](int a, int b) { return cost[a] < cost[b] || (cost[a] == cost[b] && a < b); });
            minima.push_back(cost[bucket.front()]);
        }
    }
};

struct Pair {
    std::vector<std::vector<Cost>> value;
    std::vector<std::vector<Cost>> row;
    std::vector<std::vector<Cost>> floor;

    void load(const Group& left, const Group& right)
    {
        value.resize(left.counts.size());
        row.assign(left.counts.size(), std::vector<Cost>(right.byCount.size(), Infinity));
        floor.assign(left.byCount.size(), std::vector<Cost>(right.byCount.size(), Infinity));
        for (std::size_t x = 0; x < value.size(); ++x) {
            const int a = left.counts[x];
            for (int b : right.counts) {
                auto w = read(-81000000000000LL, 81000000000000LL);
                value[x].push_back(w);
                row[x][b] = std::min(row[x][b], w);
                floor[a][b] = std::min(floor[a][b], w);
            }
        }
    }
};

class Verifier {
    int n;
    std::array<Group, Limit> groups;
    std::array<std::array<Pair, Limit>, Limit> pairs;
    std::vector<Cost> ceilings;
    std::array<int, Limit> counts { }, selected { };
    std::uint64_t profiles = 0, opened = 0, visits = 0;
    Cost counterexample = 0;

    // At fixed volumes every factor starts at its separate minimum.
    // Replace a pair minimum by a row minimum, then by its realized entry.
    // All increments are nonnegative, even when the raw pair is negative.
    bool visit(int i, Cost bound, Cost target)
    {
        if (bound >= target)
            return false;
        if (i == n) {
            counterexample = bound;
            return true;
        }
        if (i >= Limit)
            throw std::logic_error("too many groups");
        const int a = counts[i];
        const auto& group = groups[i];
        for (int x : group.byCount[a]) {
            ++visits;
            Cost next = bound + group.cost[x] - group.minima[a];
            if (next >= target)
                break;
            for (int j = 0; j < i; ++j) {
                const Pair& edge = pairs[j][i];
                const int y = selected[j];
                next += edge.value[y][x] - edge.row[y][a];
            }
            if (next >= target)
                continue;
            for (int j = i + 1; j < n; ++j) {
                const Pair& edge = pairs[i][j];
                const int b = counts[j];
                next += edge.row[x][b] - edge.floor[a][b];
            }
            selected[i] = x;
            if (visit(i + 1, next, target))
                return true;
        }
        return false;
    }

    bool enumerate(int i, int volume, Cost bound)
    {
        if (i == n) {
            ++profiles;
            const auto target = ceilings.at(volume);
            if (bound >= target)
                return false;
            ++opened;
            return visit(0, bound, target);
        }
        if (i >= Limit)
            throw std::logic_error("too many profiles");
        const auto& group = groups[i];
        const int stop = group.byCount.size();
        for (int a = 0; a < stop; ++a) {
            counts[i] = a;
            Cost next = bound + group.minima[a];
            for (int j = 0; j < i; ++j)
                next += pairs[j][i].floor[counts[j]][a];
            if (enumerate(i + 1, volume + a * group.weight, next))
                return true;
        }
        return false;
    }

public:
    void verify()
    {
        n = read(1, Limit);
        const int budgets = read(1, 30000);
        for (int i = 0; i < n; ++i)
            groups[i].load();
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                pairs[i][j].load(groups[i], groups[j]);
        for (int i = 0; i < budgets; ++i)
            ceilings.push_back(read(-2000000000000000LL, 2000000000000000LL));
        if (std::cin.peek() != std::char_traits<char>::eof())
            throw std::invalid_argument("trailing data");
        const bool improved = enumerate(0, 0, 0);
        std::cout << "{\"improved\":" << std::boolalpha << improved << ",\"profiles\":" << profiles
                  << ",\"opened\":" << opened << ",\"visits\":" << visits;
        if (improved) {
            std::cout << ",\"cost\":" << counterexample << ",\"assignment\":[";
            for (int i = 0; i < n; ++i)
                std::cout << (i ? "," : "") << selected[i];
            std::cout << "]";
        }
        std::cout << "}\n";
    }
};
} // namespace

int main()
{
    std::ios::sync_with_stdio(false);
    Verifier().verify();
}
