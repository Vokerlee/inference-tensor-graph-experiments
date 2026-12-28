// Time-limited residual search. Retain the minimum of the bounds on the
// unexpanded frontier to separate an early solution from a proof.
#include "pbqp_pivot.cpp"

namespace {

struct Limited : FoldedGuide {
    using FoldedGuide::FoldedGuide;
    Cost omitted = Infinity;
    Cost found = 0;
    Cost limit = 0;

    // With no tolerance this is the usual incumbent cutoff. For a
    // reciprocal tolerance 1/r, omitting costs >= U-floor((base+U)/(r+1))
    // certifies a relative error against the best rounded squared loss.
    Cost baseline = 0;
    Cost cutoff = 0;
    int reciprocal = 0;

    void tighten(Cost upper)
    {
        const Cost slack = reciprocal ? std::max<Cost>(0, baseline + upper) / (reciprocal + 1) : 0;
        const __int128 target = static_cast<__int128>(upper - slack) * scale;
        cutoff = static_cast<Cost>(std::max<__int128>(target, std::numeric_limits<Cost>::min()));
    }

    template<bool Sorted>
    void visit(int i, Cost base, Cursor& cursor)
    {
        if (cursor.nodes == limit) {
            omitted = std::min(omitted, base);
            return;
        }
        ++cursor.nodes;
        Axis acc = origin[i];
        Site extra = linear[i];
        for (int j = 0; j < i; ++j) {
            int b = cursor.x[j];
            for (int k = 0; k < Width; ++k)
                acc[k] += vectors[j][b][i][k];
            for (int a = 0; a < L; ++a)
                extra[a] += pair[j][i][b][a];
        }
        base += inner(acc, acc);
        Labels alternatives{};
        int count = 0;
        for (int a = 0; a < L; ++a) {
            if (!(active[i] & (1 << a)) || base + extra[a] >= cutoff)
                continue;
            int k = count++;
            if constexpr (Sorted) {
                while (k && extra[alternatives[k-1]] > extra[a]) {
                    alternatives[k] = alternatives[k-1];
                    --k;
                }
            }
            alternatives[k] = a;
        }
        for (int j = 0; j < count; ++j) {
            const int a = alternatives[j];
            const Cost bound = base + extra[a];
            if (bound >= cutoff)
                continue;
            cursor.x[i] = a;
            if (i + 1 == T) {
                cursor.best.accept(cursor.x, bound / scale);
                tighten(cursor.best.cost);
                found = cursor.nodes;
            } else {
                visit<Sorted>(i + 1, bound, cursor);
            }
        }
    }
};

int limited(const Cost* data, const Cost* guide, const Cost* order, Cost* out,
    int limit, bool sorted, Cost baseline = 0, int reciprocal = 0)
{
    if (*guide < 1 || *guide > 1048576)
        return 1;
    Cost cap = 1000000000000000LL / (*guide);
    if (!std::all_of(data, data + GraphStride, [cap](Cost x) { return x >= -cap && x <= cap; }))
        return 1;
    int seen = 0;
    for (int i = 0; i < T; ++i)
        if (order[i] >= 0 && order[i] < T)
            seen |= 1 << order[i];
    if (seen != (1 << T)-1)
        return 1;

    Row original(data, L);
    original.run(out, 5);
    Row row(data, L);
    for (int i = 0; i < T; ++i) {
        int u = order[i];
        row.unary[i] = original.unary[u];
        for (int j = i+1; j < T; ++j) {
            int v = order[j];
            for (int a = 0; a < L; ++a)
                for (int b = 0; b < L; ++b)
                    row.edge[i][j][a][b] = u < v ? original.edge[u][v][a][b]
                                                   : original.edge[v][u][b][a];
        }
    }
    Limited solver(row);
    if (!solver.prepare(guide, true, 0))
        return 1;
    solver.fold();
    solver.limit = limit;
    PrefixSquares::Cursor state{{}, original.best};
    if (baseline < -1000000000000000000LL || baseline > 1000000000000000000LL)
        return 1;
    solver.baseline = baseline;
    solver.reciprocal = reciprocal;
    solver.tighten(original.best.cost);
    if (sorted)
        solver.visit<true>(0, solver.initial, state);
    else
        solver.visit<false>(0, solver.initial, state);
    const Cost frontier = std::min(solver.omitted, solver.cutoff);
    const Cost lower = frontier / solver.scale + (frontier % solver.scale > 0);
    out[30] = state.nodes;
    out[31] = lower;
    out[32] = solver.found;
    if (solver.found) {
        out[20] = state.best.cost;
        for (int i = 0; i < T; ++i)
            out[21+order[i]] = state.best.choice[i];
    }
    Labels answer{};
    std::copy_n(out+21, T, answer.begin());
    return original.score(answer) != out[20] || out[31] > out[20];
}

} // namespace

extern "C" int audit_limit(const Cost* tables, const Cost* guides, const Cost* indices,
    Cost* out, int rows, int workers, int limit, int sorted)
{
    if (workers < 1 || workers > 4 || rows < 1 || rows > 4096 || limit < 1)
        return 1;
    int bad = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(| : bad)
    for (int r = 0; r < rows; ++r)
        bad |= limited(tables + r * GraphStride, guides + r * PrefixSquares::Stride,
            indices + r * T, out + r * 33, limit, sorted);
    return bad;
}

extern "C" int audit_tolerance(const Cost* tables, const Cost* guides, const Cost* indices,
    const Cost* baseline, Cost* out, int rows, int workers, int reciprocal)
{
    if (workers < 1 || workers > 4 || rows < 1 || rows > 4096 ||
        reciprocal < 0 || reciprocal > 1000000)
        return 1;
    int bad = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(| : bad)
    for (int r = 0; r < rows; ++r)
        bad |= limited(tables + r * GraphStride, guides + r * PrefixSquares::Stride,
            indices + r * T, out + r * 33, 50000000, true, baseline[r], reciprocal);
    return bad;
}
