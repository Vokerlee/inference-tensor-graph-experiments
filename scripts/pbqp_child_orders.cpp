// Count the prefixes that no reordering of the children can avoid.
// The original incumbent and the equality policy remain fixed.
#include "pbqp_pivot.cpp"

namespace {

void promote(Permuted& solver, int i, int label)
{
    if (!label)
        return;
    std::swap(solver.linear[i][0], solver.linear[i][label]);
    std::swap(solver.vectors[i][0], solver.vectors[i][label]);
    for (int j = 0; j < i; ++j)
        for (auto& row : solver.pair[j][i])
            std::swap(row[0], row[label]);
    for (int j = i + 1; j < T; ++j)
        std::swap(solver.pair[i][j][0], solver.pair[i][j][label]);
}

int compare_children(const Cost* data, const Cost* guide, const Cost* order,
    const Cost* target, Cost* dest)
{
    int seen = 0;
    for (int i = 0; i < T; ++i)
        if (order[i] >= 0 && order[i] < T)
            seen |= 1 << order[i];
    if (seen != (1 << T)-1 || *guide < 1 || *guide > 1048576) {
        return 1;
    }
    Cost cap = 1000000000000000LL / (*guide);
    if (!std::all_of(data, data + GraphStride, [cap](Cost x) { return x >= -cap && x <= cap; })) {
        return 1;
    }
    Row original(data, L);
    std::array<Cost, 31> initial{};
    original.run(initial.data(), 4);
    if (initial[10] != target[10])
        return 1;
    Row row(data, L);
    for (int i = 0; i < T; ++i) {
        int u = order[i];
        row.unary[i] = original.unary[u];
        for (int j = i+1; j < T; ++j) {
            int v = order[j];
            if (u < v)
                row.edge[i][j] = original.edge[u][v];
            else
                for (int a = 0; a < L; ++a)
                    for (int b = 0; b < L; ++b)
                        row.edge[i][j][a][b] = original.edge[v][u][b][a];
        }
    }
    Permuted solver(row, order, original.best.cost);
    if (!solver.prepare(guide, true, 0)) {
        return 1;
    }
    solver.fold();
    Candidate optimum{};
    optimum.cost = target[20];
    for (int i = 0; i < T; ++i) {
        if (target[21+i] < 0 || target[21+i] >= L)
            return 1;
        optimum.choice[i] = target[21+i];
    }
    if (optimum.cost > original.best.cost || original.score(optimum.choice) != optimum.cost)
        return 1;

    // Counting lower bound: filter with the final objective threshold
    // but keep the equality test against the initial one.
    PrefixSquares::Cursor lower{{}, optimum};
    solver.search<false>(0, solver.initial, lower, nullptr);
    if (lower.best.cost != optimum.cost)
        return 1;

    // Attainment: permute the already folded guide, without rebuilding
    // it or removing different labels. Only the cost and work are used
    // here since the label indices have changed.
    for (int i = 0; i < T && original.best.cost > optimum.cost; ++i) {
        int a = optimum.choice[order[i]];
        if (!(solver.active[i] & (1 << a)))
            return 1;
        promote(solver, i, a);
    }
    PrefixSquares::Cursor first{{}, original.best};
    solver.search<false>(0, solver.initial, first, nullptr);
    if (first.best.cost != optimum.cost || first.nodes != lower.nodes)
        return 1;
    dest[0] = lower.nodes;
    return 0;
}

} // namespace

extern "C" int audit_siblings(const Cost* tables, const Cost* guides, const Cost* indices,
    const Cost* targets, Cost* work, int rows)
{
    if (rows < 1 || rows > 4096)
        return 1;
    int bad = 0;
#pragma omp parallel for num_threads(4) schedule(dynamic, 1) reduction(| : bad)
    for (int i = 0; i < rows; ++i)
        bad |= compare_children(tables + i * GraphStride, guides + i * PrefixSquares::Stride,
            indices + i * T, targets + i * 31, work + i);
    return bad;
}
