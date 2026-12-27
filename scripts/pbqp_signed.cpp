// Compare paired moves using six explicit labels or three signed directions.
// A row has 576 weights, grouped as 144 contiguous quartets of input channels.
#include <tensor_inference_engine/signed_pair.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using Pair = tensor_inference_engine::SignedPair<3>;
using Cost = Pair::Cost;
constexpr int N = 144;
constexpr int Labels = 6;
using Plan = std::array<int, N>;
using Row = std::array<Cost, Labels>;
using Square = std::array<Row, Labels>;
using Fields = std::array<Pair::Unary, N>;
using Clock = std::chrono::steady_clock;
static_assert(std::endian::native == std::endian::little);

Cost number(Cost low = -100000000000000LL, Cost high = 100000000000000LL)
{
    Cost x;
    if (!std::cin.read(reinterpret_cast<char*>(&x), sizeof(x)) || x < low || x > high)
        throw std::invalid_argument("invalid signed graph stream");
    return x;
}

Cost unary(const Pair::Unary& row, int a)
{
    return row.base[Pair::axis(a)] + Pair::sign(a) * row.field[Pair::axis(a)];
}

Cost interaction(const Pair::Edge& edge, int a, int b)
{
    return Pair::sign(a) * Pair::sign(b) * edge[Pair::axis(a)][Pair::axis(b)];
}

struct Graph {
    Fields input { };
    std::array<Plan, 3> seeds { };
    std::vector<Pair::Edge> edges;
    std::vector<Square> expanded;
    std::vector<Cost> width = std::vector<Cost>(N * N);

    explicit Graph(bool dense = true)
        : edges(N * N)
        , expanded(dense ? N * N : 0)
    {
        for (auto& seed : seeds)
            for (auto& a : seed)
                a = number(0, 5);
        for (auto& row : input) {
            for (auto& a : row.base)
                a = number();
            for (auto& a : row.field)
                a = number();
        }
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) {
                for (int a = 0; a < 3; ++a)
                    for (int b = 0; b < 3; ++b) {
                        auto v = number();
                        auto& bound = width[i * N + j];
                        bound = std::max(bound, 4 * (v < 0 ? -v : v));
                        edges[i * N + j][a][b] = edges[j * N + i][b][a] = v;
                    }
                if (!dense)
                    continue;
                for (int a = 0; a < Labels; ++a)
                    for (int b = 0; b < Labels; ++b)
                        expanded[i * N + j][a][b] = expanded[j * N + i][b][a]
                            = interaction(edges[i * N + j], a, b);
            }
    }

    Cost score(const Plan& x) const
    {
        Cost total = 0;
        for (int i = 0; i < N; ++i) {
            total += unary(input[i], x[i]);
            for (int j = 0; j < i; ++j)
                total += interaction(edges[i * N + j], x[i], x[j]);
        }
        return total;
    }
};

struct Move {
    Cost change = 0;
    int i = -1, j = -1, a = -1, b = -1;
};

struct Outcome {
    Cost cost = std::numeric_limits<Cost>::max();
    Plan labels { };
    int sweeps = 0;
    int corrections = 0;
    bool operator==(const Outcome&) const = default;
};

struct State {
    const Graph& g;
    Fields local;
    Plan x;

    void accumulate(int i, int label, int direction)
    {
        const auto axis = Pair::axis(label);
        const auto s = direction * Pair::sign(label);
        const auto* edges = &g.edges[i * N];
        for (int j = 0; j < N; ++j) {
            const auto& row = edges[j][axis];
            for (int b = 0; b < 3; ++b)
                local[j].field[b] += s * row[b];
        }
    }

    State(const Graph& graph, const Plan& initial)
        : g(graph)
        , local(g.input)
        , x(initial)
    {
        for (int i = 0; i < N; ++i)
            accumulate(i, x[i], 1);
    }

    void update(int i, int label)
    {
        accumulate(i, x[i], -1);
        x[i] = label;
        accumulate(i, x[i], 1);
    }

    bool sweep(const Plan& order)
    {
        bool moved = false;
        for (int i : order) {
            auto a = 0;
            Cost best = unary(local[i], 0);
            for (int option = 1; option < Labels; ++option) {
                const auto c = unary(local[i], option);
                if (c < best) {
                    best = c;
                    a = option;
                }
            }
            if (best < unary(local[i], x[i])) {
                update(i, a);
                moved = true;
            }
        }
        return moved;
    }

    // Exclude the current contribution of the opposite endpoint. Changing
    // both labels then requires exactly one copy of their mutual edge.
    static Pair::Unary exclude(Pair::Unary u, const Pair::Edge& table, int other)
    {
        for (int k = 0; k < 3; ++k)
            u.field[k] -= Pair::sign(other) * table[k][Pair::axis(other)];
        return u;
    }

    template <bool Compact, bool Forward, bool Filter> Move bestPair() const
    {
        Move best;
        std::array<Row, N> single;
        std::array<Cost, N> current, gap;
        if constexpr (Forward || Filter)
            for (int i = 0; i < N; ++i) {
                current[i] = unary(local[i], x[i]);
                if constexpr (Filter) {
                    Cost next = std::numeric_limits<Cost>::max();
                    for (int a = 0; a < Labels; ++a)
                        if (a != x[i])
                            next = std::min(next, unary(local[i], a));
                    gap[i] = next - current[i];
                    if (gap[i] < 0)
                        throw std::logic_error("screen requires single-site stationarity");
                }
            }
        if constexpr (!Compact)
            for (int i = 0; i < N; ++i)
                for (int k = 0; k < Labels; ++k)
                    single[i][k] = unary(local[i], k);
        for (int i = 0; i < N; ++i)
            for (int j = i + 1; j < N; ++j) {
                // The two individual changes include the interactions with
                // the old endpoints. The mixed correction has four terms
                // whose magnitudes are bounded by the largest coefficient.
                if constexpr (Filter)
                    if (gap[i] + gap[j] - g.width[i * N + j] >= best.change)
                        continue;
                if constexpr (Compact) {
                    const auto& table = g.edges[i * N + j];
                    auto a = exclude(local[i], table, x[j]);
                    Pair::Unary b;
                    Cost initial;
                    if constexpr (Forward) {
                        // The fixed left label selects a contiguous row
                        // of the same block. Do not fetch a transposed copy.
                        b = local[j];
                        const auto& row = table[Pair::axis(x[i])];
                        for (int k = 0; k < 3; ++k)
                            b.field[k] -= Pair::sign(x[i]) * row[k];
                        initial = current[i] + current[j] - interaction(table, x[i], x[j]);
                    } else {
                        b = exclude(local[j], g.edges[j * N + i], x[i]);
                        initial = unary(a, x[i]) + unary(b, x[j]) + interaction(table, x[i], x[j]);
                    }
                    const auto delta = Pair::minimumCostUnchecked(a, b, table) - initial;
                    if (delta < best.change) {
                        const auto chosen = Pair::minimize(a, b, table);
                        best = { delta, i, j, static_cast<int>(chosen.left),
                            static_cast<int>(chosen.right) };
                    }
                } else {
                    const auto& table = g.expanded[i * N + j];
                    Row a, b;
                    for (int k = 0; k < Labels; ++k) {
                        a[k] = single[i][k] - table[k][x[j]];
                        b[k] = single[j][k] - table[x[i]][k];
                    }
                    const auto initial = a[x[i]] + b[x[j]] + table[x[i]][x[j]];
                    Cost low = initial;
                    for (int p = 0; p < Labels; ++p)
                        for (int q = 0; q < Labels; ++q)
                            low = std::min(low, a[p] + b[q] + table[p][q]);
                    if (low - initial < best.change) {
                        for (int p = Labels - 1; p >= 0; --p)
                            for (int q = Labels - 1; q >= 0; --q)
                                if (a[p] + b[q] + table[p][q] == low)
                                    best = { low - initial, i, j, p, q };
                    }
                }
            }
        return best;
    }
};

enum Method { Single, Multi, Wide, Small, Forward, ScreenWide, ScreenSigned };
constexpr int Restarts = 16;

template <Method Mode> Outcome solve(const Graph& graph)
{
    Outcome best;
    Plan order;
    std::mt19937 rng(17042);
    const int iterations = Mode == Multi ? Restarts : 1;
    for (int r = 0; r < iterations; ++r) {
        std::iota(order.begin(), order.end(), 0);
        if (r)
            std::shuffle(order.begin(), order.end(), rng);
        for (const auto& initial : graph.seeds) {
            State state(graph, initial);
            while (true) {
                do {
                    if (++best.sweeps > 100000)
                        throw std::logic_error("nonconvergence");
                } while (state.sweep(order));
                if constexpr (Mode == Single || Mode == Multi)
                    break;
                const auto move
                    = state.bestPair<Mode == Small || Mode == Forward || Mode == ScreenSigned,
                        Mode == Forward || Mode == ScreenSigned,
                        Mode == ScreenWide || Mode == ScreenSigned>();
                if (!move.change)
                    break;
                state.update(move.i, move.a);
                state.update(move.j, move.b);
                ++best.corrections;
            }
            const auto cost = graph.score(state.x);
            if (std::tie(cost, state.x) < std::tie(best.cost, best.labels)) {
                best.cost = cost;
                best.labels = state.x;
            }
        }
    }
    return best;
}

using Batch = std::vector<Outcome>;

Batch optimize(const std::vector<Graph>& graphs, int method, int team)
{
    Batch answers(graphs.size());
    int workers = 0;
#pragma omp parallel num_threads(team)
    {
#pragma omp single
        workers = omp_get_num_threads();
#pragma omp for schedule(dynamic, 1)
        for (std::size_t i = 0; i < graphs.size(); ++i) {
            switch (method) {
            case Single:
                answers[i] = solve<Single>(graphs[i]);
                break;
            case Multi:
                answers[i] = solve<Multi>(graphs[i]);
                break;
            case Wide:
                answers[i] = solve<Wide>(graphs[i]);
                break;
            case Small:
                answers[i] = solve<Small>(graphs[i]);
                break;
            case Forward:
                answers[i] = solve<Forward>(graphs[i]);
                break;
            case ScreenWide:
                answers[i] = solve<ScreenWide>(graphs[i]);
                break;
            case ScreenSigned:
                answers[i] = solve<ScreenSigned>(graphs[i]);
                break;
            default:
                std::terminate();
            }
        }
    }
    if (workers != team)
        throw std::runtime_error("team size");
    return answers;
}
} // namespace

int main(int argc, char** argv)
{
    const bool compare = argc == 2 && std::string(argv[1]) == "--screen";
    const bool layer = argc == 2 && std::string(argv[1]) == "--layer";
    const bool pairOnly = argc == 2 && std::string(argv[1]) == "--paired-layer";
    if (argc != 1 && !compare && !layer && !pairOnly)
        throw std::invalid_argument("expected --screen, --layer or --paired-layer");
    std::ios::sync_with_stdio(false);
    omp_set_dynamic(0);
    std::array<int, 4> cpus { };
#pragma omp parallel num_threads(4)
    {
        if (omp_get_num_threads() != 4)
            std::terminate();
        cpus[omp_get_thread_num()] = sched_getcpu();
    }
    std::cerr << "places " << omp_get_num_places();
    for (auto cpu : cpus)
        std::cerr << " " << cpu;
    std::cerr << "\n";
    const int size = number(1, layer || pairOnly ? 64 : 32);
    std::vector<Graph> graphs;
    graphs.reserve(size);
    for (int i = 0; i < size; ++i)
        graphs.emplace_back(!layer && !pairOnly);
    if (std::cin.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("excess data");
    std::array<Batch, 7> answers;
    if (layer || pairOnly) {
        if (layer) {
            answers[Single] = optimize(graphs, Single, 4);
            answers[Multi] = optimize(graphs, Multi, 4);
        }
        answers[Small] = optimize(graphs, ScreenSigned, 4);
    } else {
        std::vector<int> order(compare ? 14 : 8);
        std::iota(order.begin(), order.end(), 0);
        std::mt19937 rng(782);
        for (int r = -1; r < 15; ++r) {
            std::shuffle(order.begin(), order.end(), rng);
            for (auto job : order) {
                int method = job / 2, team = job % 2 ? 4 : 1;
                const auto start = Clock::now();
                auto result = optimize(graphs, method, team);
                const auto elapsed
                    = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
                          .count();
                if (answers[method].empty())
                    answers[method] = result;
                if (answers[method] != result)
                    throw std::logic_error("inconsistent results");
                if (r >= 0)
                    std::cout << "run " << method << " " << team << " " << elapsed << "\n";
            }
        }
        if (compare
            && (answers[Forward] != answers[Small] || answers[ScreenWide] != answers[Small]
                || answers[ScreenSigned] != answers[Small]))
            throw std::logic_error("a screening or traversal change affected the solution");
        if (answers[Wide] != answers[Small])
            throw std::logic_error("expanded and signed pair minima disagree");
    }
    for (int mode : { Single, Multi, Small })
        for (const auto& row : answers[mode]) {
            std::cout << "plan " << mode << " " << row.cost << " " << row.sweeps << " "
                      << row.corrections;
            for (auto a : row.labels)
                std::cout << " " << a;
            std::cout << "\n";
        }
}
