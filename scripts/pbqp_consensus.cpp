// Count agreeing starts before an optional exact proof on the same row.
#include "pbqp_pivot.cpp"

// Mode 0 records each local minimum. Mode 1 uses the same local steps
// without writing the nine witnesses and proves only disputed costs.
extern "C" int audit_starts(const Cost* tables, const Cost* guides, const Cost* indices,
    Cost* out, Cost* records, int rows, int workers, int mode)
{
    if (workers < 1 || workers > 4 || rows < 1 || rows > 4096 ||
        (mode != 0 && mode != 1) || (!mode && !records))
        return 1;
    int bad = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(| : bad)
    for (int r = 0; r < rows; ++r) {
        const Cost* table = tables + r * GraphStride;
        Cost* dest = out + r * 31;
        constexpr Cost cap = 1000000000000000LL;
        if (!std::all_of(table, table + GraphStride, [](Cost x) { return x >= -cap && x <= cap; })) {
            bad |= 1;
            continue;
        }
        Row row(table, L);
        Candidate intact, local, pairs;
        bool agree = true;
        for (int a = 0; a < L; ++a) {
            Labels start;
            start.fill(a);
            intact.accept(start, row.score(start));
            auto one = row.descend(start);
            local.accept(one.choice, one.cost);
            auto result = row.exchange(one);
            if (a && result.cost != pairs.cost)
                agree = false;
            pairs.accept(result.choice, result.cost);
            if (!mode) {
                Cost* slot = records + (r * L + a) * (1 + T);
                *slot++ = result.cost;
                std::copy(result.choice.begin(), result.choice.end(), slot);
            }
        }
        if (mode && !agree) {
            bad |= solve_order<false>(table, guides + r * PrefixSquares::Stride,
                indices + r * T, dest);
        } else {
            for (const auto& choice : {intact, local, pairs}) {
                *dest++ = choice.cost;
                dest = std::copy(choice.choice.begin(), choice.choice.end(), dest);
            }
            *dest = 0;
        }
    }
    return bad;
}
