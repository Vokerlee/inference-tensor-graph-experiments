// Recombine nine feedback traversals, one alternative per physical tap.
// Each invocation operates on one real 64-channel decoder layer.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <vector>

namespace {

constexpr int L = 9, T = 9, Channels = 64;
using Cost = std::int64_t;
using Labels = std::array<int, T>;
using Site = std::array<Cost, L>;
using Fields = std::array<Site, T>;
using Interactions = std::array<std::array<std::array<Site, L>, T>, T>;
constexpr Cost Infinity = std::numeric_limits<Cost>::max();

struct Candidate {
    Labels choice{};
    Cost cost = Infinity;

    void accept(const Labels& values, Cost value)
    {
        if (value < cost) {
            cost = value;
            choice = values;
        }
    }
};

struct Row {
    Fields unary{};
    Interactions edge{};
    int count{};
    Candidate best{};
    std::int64_t nodes{};

    explicit Row(const Cost* input, int labels)
        : count(labels)
    {
        for (auto& site : unary) {
            std::copy_n(input, L, site.begin());
            input += L;
        }
        // Unordered pairs are serialized in increasing lexicographic order.
        for (int i = 0; i < T; ++i)
            for (int j = i + 1; j < T; ++j)
                for (auto& line : edge[i][j]) {
                    std::copy_n(input, L, line.begin());
                    input += L;
                }
    }

    Cost score(const Labels& x) const
    {
        Cost sum = 0;
        for (int i = 0; i < T; ++i) {
            sum += unary[i][x[i]];
            for (int j = i + 1; j < T; ++j)
                sum += edge[i][j][x[i]][x[j]];
        }
        return sum;
    }

    Candidate descend(Labels x) const
    {
        bool changed;
        do {
            changed = false;
            for (int i = 0; i < T; ++i) {
                Site current = unary[i];
                for (int j = 0; j < i; ++j)
                    for (int a = 0; a < count; ++a)
                        current[a] += edge[j][i][x[j]][a];
                for (int j = i + 1; j < T; ++j)
                    for (int a = 0; a < count; ++a)
                        current[a] += edge[i][j][a][x[j]];
                int k =
                    std::min_element(current.begin(), current.begin() + count) - current.begin();
                if (current[k] < current[x[i]]) {
                    x[i] = k;
                    changed = true;
                }
            }
        } while (changed);
        return {x, score(x)};
    }

    // Start from a coordinate minimum and repeatedly take the best strict
    // change of at most two sites, checking all 36 unordered pairs.
    Candidate exchange(Candidate x) const
    {
        while (true) {
            Fields field = unary;
            for (int i = 0; i < T; ++i) {
                for (int j = i + 1; j < T; ++j) {
                    for (int a = 0; a < count; ++a) {
                        field[i][a] += edge[i][j][a][x.choice[j]];
                        field[j][a] += edge[i][j][x.choice[i]][a];
                    }
                }
            }
            Candidate next = x;
            for (int i = 0; i < T; ++i) {
                const int u = x.choice[i];
                for (int j = i + 1; j < T; ++j) {
                    const int v = x.choice[j];
                    const auto& e = edge[i][j];
                    const Cost base = x.cost - field[i][u] - field[j][v] + e[u][v];
                    Site other;
                    for (int b = 0; b < count; ++b)
                        other[b] = field[j][b] - e[u][b];
                    for (int a = 0; a < count; ++a) {
                        const Cost first = base + field[i][a] - e[a][v];
                        for (int b = 0; b < count; ++b) {
                            const Cost total = first + other[b] + e[a][b];
                            if (total < next.cost) {
                                next = x;
                                next.choice[i] = a;
                                next.choice[j] = b;
                                next.cost = total;
                            }
                        }
                    }
                }
            }
            if (next.cost == x.cost)
                return x;
            x = next;
        }
    }

    // Move row and column minima into endpoint costs. Residuals are nonnegative.
    void project()
    {
        for (int i = 0; i < T; ++i)
            for (int j = i + 1; j < T; ++j) {
                auto& e = edge[i][j];
                for (int a = 0; a < count; ++a) {
                    Cost m = *std::min_element(e[a].begin(), e[a].begin() + count);
                    unary[i][a] += m;
                    for (int b = 0; b < count; ++b)
                        e[a][b] -= m;
                }
                for (int b = 0; b < count; ++b) {
                    Cost m = Infinity;
                    for (int a = 0; a < count; ++a)
                        m = std::min(m, e[a][b]);
                    unary[j][b] += m;
                    for (int a = 0; a < count; ++a)
                        e[a][b] -= m;
                }
            }
    }

    void visit(int i, Cost fixed, const Fields& fields, Labels& x)
    {
        ++nodes;
        if (i == T - 1) {
            auto first = fields[i].begin();
            auto cheapest = std::min_element(first, first + count);
            x[i] = cheapest - first;
            best.accept(x, fixed + *cheapest);
            return;
        }
        Cost floor = fixed;
        for (int j = i + 1; j < T; ++j)
            floor += *std::min_element(fields[j].begin(), fields[j].begin() + count);
        for (int a = 0; a < count; ++a) {
            if (floor + fields[i][a] >= best.cost)
                continue;
            x[i] = a;
            Cost subtotal = fixed + fields[i][a];
            Cost bound = subtotal;
            Fields next;
            for (int j = i + 1; j < T; ++j) {
                Cost m = Infinity;
                for (int b = 0; b < count; ++b) {
                    next[j][b] = fields[j][b] + edge[i][j][a][b];
                    m = std::min(m, next[j][b]);
                }
                bound += m;
            }
            if (bound < best.cost)
                visit(i + 1, subtotal, next, x);
        }
    }

    // Integer message averaging is a competing factor reparameterization.
    void balance()
    {
        for (int iter = 0; iter < 6; ++iter)
            for (int i = 0; i < T; ++i)
                for (int j = i + 1; j < T; ++j) {
                    auto& e = edge[i][j];
                    for (int a = 0; a < count; ++a) {
                        auto m = *std::min_element(e[a].begin(), e[a].begin() + count);
                        auto move = (m - unary[i][a]) / 2;
                        unary[i][a] += move;
                        for (int b = 0; b < count; ++b)
                            e[a][b] -= move;
                    }
                    for (int b = 0; b < count; ++b) {
                        Cost m = Infinity;
                        for (int a = 0; a < count; ++a)
                            m = std::min(m, e[a][b]);
                        auto move = (m - unary[j][b]) / 2;
                        unary[j][b] += move;
                        for (int a = 0; a < count; ++a)
                            e[a][b] -= move;
                    }
                }
    }

    // A, B and C are consecutive triples of taps. For fixed A,B we need
    // min_C(F(A,C)+G(B,C)). First allow F and G to choose different C.
    // Agree on one more digit of C only if lower bounds cannot settle it.
    static constexpr int N = L * L * L;
    using Triple = std::array<int, 3>;

    struct Bound {
        Cost root;
        Site first;
        std::array<Site, L> second;
    };

    struct Side {
        Cost internal;
        std::array<Site, 3> link;
        Bound minimum;
    };

    using Block = std::array<Side, N>;
    using Tail = std::array<std::array<Site, L>, L>;

    static Triple triple(int id) { return {id / (L * L), id / L % L, id % L}; }

    Cost within(int start, Triple a) const
    {
        Cost value = 0;
        for (int i = 0; i < 3; ++i) {
            value += unary[start + i][a[i]];
            for (int j = i + 1; j < 3; ++j)
                value += edge[start + i][start + j][a[i]][a[j]];
        }
        return value;
    }

    std::array<Site, 3> link(int u, int v, Triple a) const
    {
        std::array<Site, 3> costs{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int b = 0; b < L; ++b)
                    costs[j][b] += edge[u + i][v + j][a[i]][b];
        return costs;
    }

    static Cost eval(const std::array<Site, 3>& terms, Triple z)
    {
        return terms[0][z[0]] + terms[1][z[1]] + terms[2][z[2]];
    }

    // Replacement of a by b at site i is safe if every possible
    // environment makes b strictly cheaper. Exact duplicates keep the
    // smaller label to preserve depth-first tie handling.
    struct Domain {
        std::array<int, L> label{};
        int size = 0;

        const int* begin() const { return label.data(); }

        const int* end() const { return begin() + size; }
    };

    using Allowed = std::array<Domain, T>;

    Cost interaction(int i, int j, int a, int b) const
    {
        return i < j ? edge[i][j][a][b] : edge[j][i][b][a];
    }

    bool discard(const Allowed& allowed, int i, int a, int b) const
    {
        Cost gap = unary[i][a] - unary[i][b];
        bool same = (b < a && gap == 0);
        for (int j = 0; j < T; ++j) {
            if (i == j)
                continue;
            Cost low = Infinity;
            for (int c : allowed[j]) {
                Cost change = interaction(i, j, a, c) - interaction(i, j, b, c);
                low = std::min(low, change);
                same = same && change == 0;
            }
            gap += low;
        }
        return same || gap > 0;
    }

    Allowed domains(bool reduce) const
    {
        Allowed result{};
        for (auto& d : result)
            for (int a = 0; a < L; ++a)
                d.label[d.size++] = a;
        if (!reduce)
            return result;
        bool changed;
        do {
            changed = false;
            for (int i = 0; i < T; ++i) {
                auto& d = result[i];
                for (int p = 0; p < d.size;) {
                    const int a = d.label[p];
                    bool drop = false;
                    for (int b : d)
                        if (b != a && discard(result, i, a, b)) {
                            drop = true;
                            break;
                        }
                    if (!drop) {
                        ++p;
                        continue;
                    }
                    for (int k = p + 1; k < d.size; ++k)
                        d.label[k - 1] = d.label[k];
                    --d.size;
                    changed = true;
                }
            }
        } while (changed);
        return result;
    }

    struct Triples {
        std::array<int, N> choices;
        int n = 0;

        Triples(const Allowed& allowed, int first)
        {
            for (int a : allowed[first])
                for (int b : allowed[first + 1])
                    for (int c : allowed[first + 2])
                        choices[n++] = (a * L + b) * L + c;
        }

        const int* begin() const { return choices.data(); }

        const int* end() const { return begin() + n; }
    };

    void fill(int start, Block& side, const Tail& share, const Allowed& allowed,
        const Triples& ids) const
    {
        for (int s : ids) {
            auto a = triple(s);
            auto& p = side[s];
            p.internal = within(start, a);
            p.link = link(start, 6, a);
            auto& b = p.minimum;
            b.root = Infinity;
            for (int i : allowed[6]) {
                b.first[i] = Infinity;
                for (int j : allowed[7]) {
                    Cost m = Infinity;
                    for (int k : allowed[8])
                        m = std::min(m, share[i][j][k] + p.link[2][k]);
                    m += p.link[0][i] + p.link[1][j];
                    b.second[i][j] = m;
                    b.first[i] = std::min(b.first[i], m);
                }
                b.root = std::min(b.root, b.first[i]);
            }
        }
    }

    void meet(bool centered, bool reduce)
    {
        const Allowed allowed = domains(reduce);
        const Triples A(allowed, 0), B(allowed, 3), C(allowed, 6);
        // A transfer between the two shares of C cancels for every leaf.
        // At the best intact/descent prefix, balanced shares differ by at
        // most one unit after adding the links from A and B respectively.
        auto& x = best.choice;
        auto left0 = link(0, 6, {x[0], x[1], x[2]});
        auto right0 = link(3, 6, {x[3], x[4], x[5]});
        Tail total, first, second;
        for (int t : C) {
            auto c = triple(t);
            auto [i, j, k] = c;
            Cost all = within(6, c);
            Cost shift = centered ? eval(right0, c) - eval(left0, c) : 0;
            total[i][j][k] = all;
            first[i][j][k] = (all + shift) / 2;
            second[i][j][k] = all - first[i][j][k];
        }
        Block left, right;
        fill(0, left, first, allowed, A);
        fill(3, right, second, allowed, B);
        std::array<Cost, N> bias;
        for (int b : B)
            bias[b] = right[b].internal + right[b].minimum.root;
        nodes = 0;
        for (int a : A) {
            auto u = triple(a);
            auto cross = link(0, 3, u);
            auto& p = left[a];
            for (int b : B) {
                auto v = triple(b);
                Cost partial = p.internal + eval(cross, v);
                if (partial + p.minimum.root + bias[b] >= best.cost)
                    continue;
                auto& q = right[b];
                Cost base = partial + q.internal;
                ++nodes;
                for (int i : allowed[6]) {
                    if (base + p.minimum.first[i] + q.minimum.first[i] >= best.cost)
                        continue;
                    for (int j : allowed[7]) {
                        if (base + p.minimum.second[i][j] + q.minimum.second[i][j] >= best.cost)
                            continue;
                        Cost start =
                            base + p.link[0][i] + q.link[0][i] + p.link[1][j] + q.link[1][j];
                        for (int k : allowed[8]) {
                            Cost candidate = start + total[i][j][k] + p.link[2][k] + q.link[2][k];
                            if (candidate < best.cost)
                                best.accept({u[0], u[1], u[2], v[0], v[1], v[2], i, j, k},
                                    candidate);
                        }
                    }
                }
            }
        }
        ++nodes;
    }

    void run(Cost* out, int method = 0)
    {
        Candidate intact, local, pairs;
        for (int a = 0; a < count; ++a) {
            Labels start;
            start.fill(a);
            intact.accept(start, score(start));
            Candidate solution = descend(start);
            local.accept(solution.choice, solution.cost);
            if (method == 5) {
                Candidate result = exchange(solution);
                pairs.accept(result.choice, result.cost);
            }
        }
        best = local;
        if (method == 5) {
            best = pairs;
        } else if (method == 4) {
            // Supply just the common initial upper bound to the embedded search.
        } else if (method >= 2) {
            meet(method == 3, method == 6);
        } else {
            if (method == 1)
                balance();
            project();
            Labels x{};
            visit(0, 0, unary, x);
        }
        for (auto& s : {intact, local, best}) {
            *out++ = s.cost;
            for (int k : s.choice)
                *out++ = k;
        }
        *out = nodes;
    }
};

// The guide is any integer embedding with zeros before each tap.
// Floating-point construction only affects pruning, never the optimum.
struct PrefixSquares {
    static constexpr int Width = L - 1;
    static constexpr int Rank = T * Width;
    static constexpr int Stride = 1 + (1 + Rank) * Rank;
    using Axis = std::array<Cost, Width>;
    using Vector = std::array<Axis, T>;
    using Vectors = std::array<std::array<Vector, L>, T>;

    Cost scale, initial{};
    Vector origin{};
    Vectors vectors{};
    Fields linear{};
    Interactions pair{};
    std::array<int, T> active{};
    Row& row;

    static Cost dot(const Vector& a, const Vector& b)
    {
        Cost sum = 0;
        for (int i = 0; i < T; ++i)
            for (int j = 0; j < Width; ++j)
                sum += a[i][j] * b[i][j];
        return sum;
    }

    static bool read(Vector& v, const Cost*& data, int first)
    {
        for (int i = 0; i < T; ++i)
            for (auto& value : v[i]) {
                value = *data++;
                if (value < -5000000 || value > 5000000 || (i < first && value != 0))
                    return false;
            }
        return true;
    }

    // Labels producing identical factors are interchangeable. Keep the
    // earliest one in the original depth-first traversal for tied optima.
    bool equivalent(int i, int a, int b) const
    {
        if (row.unary[i][a] != row.unary[i][b])
            return false;
        for (int j = 0; j < i; ++j)
            for (int k = 0; k < L; ++k)
                if (row.edge[j][i][k][a] != row.edge[j][i][k][b])
                    return false;
        for (int j = i + 1; j < T; ++j)
            if (row.edge[i][j][a] != row.edge[i][j][b])
                return false;
        return true;
    }

    explicit PrefixSquares(Row& r)
        : scale(0)
        , row(r)
    {
    }

    // Move the guide origin toward the product of the label hulls.
    // Only the integer displacement enters prepare(). Remainders are
    // rebuilt from the original objective, so convergence is optional.
    void translate(int iterations)
    {
        if (!iterations)
            return;
        using Real = std::array<std::array<double, Width>, T>;
        Real offset{};
        for (int step = 0; step < iterations; ++step) {
            Vector vertex{};
            for (int i = 0; i < T; ++i) {
                double smallest = 0;
                int label = 0;
                for (int a = 1; a < L; ++a) {
                    double score = 0;
                    for (int j = i; j < T; ++j)
                        for (int k = 0; k < Width; ++k)
                            score += (origin[j][k] + offset[j][k]) * vectors[i][a][j][k];
                    if (score < smallest) {
                        smallest = score;
                        label = a;
                    }
                }
                for (int j = i; j < T; ++j)
                    for (int k = 0; k < Width; ++k)
                        vertex[j][k] += vectors[i][label][j][k];
            }
            double gain = 0, magnitude = 0;
            for (int j = 0; j < T; ++j) {
                for (int k = 0; k < Width; ++k) {
                    double d = vertex[j][k] - offset[j][k];
                    gain -= d * (origin[j][k] + offset[j][k]);
                    magnitude += d * d;
                }
            }
            if (gain <= 0 || magnitude == 0)
                break;
            double fraction = std::min(1.0, gain / magnitude);
            for (int j = 0; j < T; ++j)
                for (int k = 0; k < Width; ++k)
                    offset[j][k] += fraction * (vertex[j][k] - offset[j][k]);
        }
        // Every coordinate is a convex combination of sums of at most
        // nine entries of magnitude <= 5e6. Clamp before integer search.
        for (int j = 0; j < T; ++j)
            for (int k = 0; k < Width; ++k)
                origin[j][k] = -std::clamp<Cost>(std::llround(offset[j][k]), -45000000, 45000000);
    }

    bool prepare(const Cost* data, bool aliases, int iterations)
    {
        scale = *data++;
        if (scale < 1 || scale > 1048576 || !read(origin, data, 0))
            return false;
        for (int i = 0; i < T; ++i)
            for (int a = 1; a < L; ++a)
                if (!read(vectors[i][a], data, i))
                    return false;
        translate(iterations);
        // Accumulated coordinates are <= 9e7 in magnitude. The norm,
        // constant and all adjusted remainders together fit int64.
        initial = -dot(origin, origin);
        for (int i = 0; i < T; ++i) {
            active[i] = (1 << L) - 1;
            Cost m = Infinity;
            for (int a = 0; a < L; ++a) {
                if (aliases)
                    for (int b = 0; b < a; ++b)
                        if (equivalent(i, a, b)) {
                            active[i] &= ~(1 << a);
                            break;
                        }
                auto& v = vectors[i][a];
                linear[i][a] = scale * row.unary[i][a] - 2 * dot(v, origin) - dot(v, v);
                m = std::min(m, linear[i][a]);
            }
            initial += m;
            for (auto& value : linear[i])
                value -= m;
            for (int j = i + 1; j < T; ++j) {
                auto& e = pair[i][j];
                m = Infinity;
                for (int a = 0; a < L; ++a)
                    for (int b = 0; b < L; ++b) {
                        e[a][b] =
                            scale * row.edge[i][j][a][b] - 2 * dot(vectors[i][a], vectors[j][b]);
                        m = std::min(m, e[a][b]);
                    }
                initial += m;
                for (auto& line : e)
                    for (auto& value : line)
                        value -= m;
            }
        }
        return true;
    }

    struct Cursor {
        Labels x{};
        Candidate best;
        Cost nodes = 0;
        Cost chunks = 1;
    };

    struct Branch {
        int depth;
        Cost base;
        Vector acc;
        Cursor state;
    };

    // On reaching the quota, pause only at the entrance to a subtree.
    // Unwinding in DFS order records a disjoint cover of all remaining work.
    template<bool bounded>
    void visit(int i, Cost base, const Vector& acc, Cursor& state, int quota,
        std::vector<Branch>* waiting) const
    {
        if constexpr (bounded) {
            if (state.nodes == quota) {
                waiting->push_back({i, base, acc, {state.x, state.best}});
                return;
            }
        }
        ++state.nodes;
        Site costs = linear[i];
        for (int j = 0; j < i; ++j)
            for (int a = 0; a < L; ++a)
                costs[a] += pair[j][i][state.x[j]][a];
        for (int a = 0; a < L; ++a) {
            if (!(active[i] & (1 << a)))
                continue;
            const auto& v = vectors[i][a];
            Cost bound = base + costs[a];
            for (int k = 0; k < Width; ++k) {
                Cost value = acc[i][k] + v[i][k];
                bound += value * value;
            }
            if (bound >= scale * state.best.cost)
                continue;
            state.x[i] = a;
            if (i + 1 == T) {
                state.best.accept(state.x, bound / scale);
                continue;
            }
            Vector next{};
            for (int j = i + 1; j < T; ++j)
                for (int k = 0; k < Width; ++k)
                    next[j][k] = acc[j][k] + v[j][k];
            visit<bounded>(i + 1, bound, next, state, quota, waiting);
        }
    }

    void distribute(int i, Cost base, const Vector& acc, Cursor& state, int quota) const
    {
        std::vector<Branch> waiting;
        visit<true>(i, base, acc, state, quota, &waiting);
        if (waiting.empty())
            return;
        // The vector is stable and all children share the immutable solver.
        // Tied solutions must use serial traversal order, not completion order.
#pragma omp taskgroup
        {
            for (auto& branch : waiting) {
                Branch* work = &branch;
#pragma omp task firstprivate(work)
                distribute(work->depth, work->base, work->acc, work->state, quota);
            }
        }
        for (const auto& branch : waiting) {
            const Cursor& result = branch.state;
            state.nodes += result.nodes;
            state.chunks += result.chunks;
            state.best.accept(result.best.choice, result.best.cost);
        }
    }
};

} // namespace

extern "C" void combine_orders(const std::int64_t* tables, std::int64_t* out, int labels,
    int threads)
{
    constexpr int stride = T * L + (T * (T - 1) / 2) * L * L;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int r = 0; r < Channels; ++r) {
        Row row(tables + r * stride, labels);
        row.run(out + r * (3 * (1 + T) + 1));
    }
}

// Mode 6 first removes identical or strictly dominated labels before splitting.
// Mode 5 keeps the best pairwise improvement from all coordinate minima.
// Mode 4 returns the multi-start solution twice, with zero exact-search visits.
extern "C" int replay_orders(const std::int64_t* tables, std::int64_t* out, int rows, int method,
    int threads)
{
    constexpr int stride = T * L + (T * (T - 1) / 2) * L * L;
    if (rows <= 0 || method < 0 || method > 6 || threads < 1 || threads > 4)
        return 1;
    // The sample reader accepts only costs below 10^14 in magnitude.
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(rows) * stride; ++i)
        if (tables[i] <= -100000000000000LL || tables[i] >= 100000000000000LL)
            return 2;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
    for (int r = 0; r < rows; ++r) {
        Row row(tables + r * stride, L);
        row.run(out + r * (3 * (1 + T) + 1), method);
    }
    return 0;
}

extern "C" int solve_portions(const std::int64_t* tables, const std::int64_t* guides,
    std::int64_t* out, int rows, int threads, int aliases, int iterations, int quota, Cost* chunks)
{
    if (quota < 0 || (quota && !chunks))
        return 1;
    if (iterations < 0 || iterations > 64)
        return 1;
    constexpr int stride = T * L + (T * (T - 1) / 2) * L * L;
    if (rows <= 0 || rows > 4096 || threads < 1 || threads > 4)
        return 1;
    int bad = 0;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1) reduction(| : bad)
    for (int r = 0; r < rows; ++r) {
        auto costs = tables + r * stride;
        auto guide = guides + r * PrefixSquares::Stride;
        if (*guide < 1 || *guide > 1048576) {
            bad = 1;
            continue;
        }
        Cost cap = 1000000000000000LL / (*guide);
        if (!std::all_of(costs, costs + stride, [cap](Cost w) { return w >= -cap && w <= cap; })) {
            bad = 1;
            continue;
        }
        Row row(costs, L);
        PrefixSquares solver(row);
        if (!solver.prepare(guide, aliases != 0, iterations)) {
            bad = 1;
            continue;
        }
        auto dest = out + r * 31;
        row.run(dest, 4);
        PrefixSquares::Cursor state{{}, row.best};
        if (quota)
            solver.distribute(0, solver.initial, solver.origin, state, quota);
        else
            solver.visit<false>(0, solver.initial, solver.origin, state, 0, nullptr);
        row.nodes = state.nodes;
        row.best = state.best;
        if (chunks)
            chunks[r] = state.chunks;
        if (row.best.cost != row.score(row.best.choice))
            bad = 1;
        dest[20] = row.best.cost;
        for (int i = 0; i < T; ++i)
            dest[21 + i] = row.best.choice[i];
        dest[30] = row.nodes;
    }
    return bad;
}

extern "C" int solve_translated(const std::int64_t* tables, const std::int64_t* guides,
    std::int64_t* out, int rows, int threads, int aliases, int iterations)
{
    return solve_portions(tables, guides, out, rows, threads, aliases, iterations, 0, nullptr);
}

extern "C" int solve_squares(const std::int64_t* tables, const std::int64_t* guides,
    std::int64_t* out, int rows, int threads, int aliases)
{
    return solve_translated(tables, guides, out, rows, threads, aliases, 0);
}
