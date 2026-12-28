// Separate from the optimizer. Exhaust every eligible winning order
// and worker on a small set of deadlines, up to renaming idle workers.
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
constexpr int N = 256;
constexpr int K = 32;
constexpr int P = 5;
using Profile = std::array<int, N>;

struct Request {
    std::vector<std::pair<int, int>> orders;
};

struct Choice {
    int lane, order, work, start, end;
};

struct Proof {
    long long nodes = 0;
    int workers, count;
    std::array<int, K> owner;
    std::array<Profile, K> demand{};
    std::array<Profile, P> free{};
    std::array<Request, N> requests;
    std::array<bool, N> used{};

    // In deadline order, add w until an existing milestone already
    // implies this much work. Other deadlines remain unchanged.
    int fit(int lane, int order, int work, int start) const
    {
        int i = start;
        while (i < count && demand[order][i] < work) {
            if (work-demand[order][i] > free[lane][i])
                return -1;
            ++i;
        }
        return i;
    }

    bool possible(const Profile& pending, int length, int active)
    {
        ++nodes;
        Profile next;
        int n = 0, least = P*K+1, pivot = -1;
        std::array<Choice, P*K> best;
        for (int k = 0; k < length; ++k) {
            int g = pending[k];
            const auto& row = requests[g].orders;
            if (std::any_of(row.begin(), row.end(), [&](auto entry) {
                    return demand[entry.first][g] >= entry.second;
                }))
                continue;
            next[n++] = g;
            int ways = 0;
            std::array<Choice, P*K> options;
            for (auto [j, w] : row) {
                int first = owner[j] < 0 ? 0 : owner[j];
                int end = owner[j] < 0 ? std::min(workers, active+1) : first+1;
                for (int l = first; l < end; ++l) {
                    int t = fit(l, j, w, g);
                    if (t >= 0)
                        options[ways++] = {l, j, w, g, t};
                }
                if (ways >= least)
                    break;
            }
            if (!ways) {
                used[g] = true;
                return false;
            }
            if (ways < least) {
                least = ways;
                pivot = g;
                std::copy_n(options.begin(), ways, best.begin());
            }
        }
        if (!n)
            return true;
        used[pivot] = true;
        for (int b = 0; b < least; ++b) {
            auto [l, j, w, start, end] = best[b];
            int old_lane = owner[j];
            owner[j] = l;
            Profile prior;
            for (int t = start; t < end; ++t) {
                prior[t] = demand[j][t];
                free[l][t] -= w-prior[t];
                demand[j][t] = w;
            }
            if (possible(next, n, std::max(active, l+1)))
                return true;
            for (int t = start; t < end; ++t) {
                free[l][t] += w-prior[t];
                demand[j][t] = prior[t];
            }
            owner[j] = old_lane;
        }
        return false;
    }

    void verify()
    {
        owner.fill(-1);
        std::cin >> workers >> count;
        assert(std::cin && workers > 0 && workers <= P && count > 0 && count <= N);
        Profile priority;
        int previous = 0;
        for (int i = 0; i < count; ++i) {
            int due, size;
            std::cin >> due >> size;
            assert(std::cin && due >= previous && size >= 0 && size <= K);
            for (auto& lane : free)
                lane[i] = due;
            previous = due;
            priority[i] = i;
            for (int k = 0; k < size; ++k) {
                int order, cost;
                std::cin >> order >> cost;
                assert(std::cin && order >= 0 && order < K && cost > 0 && cost <= due);
                requests[i].orders.emplace_back(order, cost);
            }
        }
        std::stable_sort(priority.begin(), priority.begin()+count, [&](int a, int b) {
            auto x = requests[a].orders.size(), y = requests[b].orders.size();
            return x != y ? x < y : a > b;
        });
        if (possible(priority, count, 0)) {
            std::cout << "feasible\n";
            return;
        }
        std::cout << "excluded " << nodes;
        for (int i = 0; i < count; ++i)
            if (used[i])
                std::cout << ' ' << i;
        std::cout << '\n';
    }
};
}

int main()
{
    Proof proof{};
    proof.verify();
}
