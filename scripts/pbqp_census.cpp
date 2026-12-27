// A deliberately separate implementation. Inspect every label vector once.
// Each group of three sites has 9^3 states. The three arrays passed in
// contain all 45 original terms, each assigned to exactly one array.
#include <cstdint>
#include <limits>

using Integer = std::int64_t;

extern "C" int census(const Integer* ab, const Integer* ac, const Integer* bc, int states,
    Integer claimed, Integer heuristic, Integer* out)
{
    if (states <= 0 || states > 729)
        return 1;
    const auto limit = std::numeric_limits<Integer>::max() / 4;
    for (int k = 0; k < states * states; ++k) {
        if (ab[k] < -limit || ab[k] > limit || ac[k] < -limit || ac[k] > limit || bc[k] < -limit ||
            bc[k] > limit)
            return 2;
    }
    Integer lowest = std::numeric_limits<Integer>::max(), ties = 0, below = 0, equal = 0;
#pragma omp parallel for num_threads(4) schedule(static) reduction(min : lowest)                   \
    reduction(+ : ties, below, equal)
    for (int i = 0; i < states; ++i) {
        for (int j = 0; j < states; ++j) {
            const Integer base = ab[i * states + j];
            const Integer* left = ac + i * states;
            const Integer* right = bc + j * states;
            Integer local = std::numeric_limits<Integer>::max(), hit = 0, better = 0, same = 0;
#pragma omp simd reduction(min : local) reduction(+ : hit, better, same)
            for (int k = 0; k < states; ++k) {
                const Integer value = base + left[k] + right[k];
                if (value < local)
                    local = value;
                hit += value == claimed;
                better += value < heuristic;
                same += value == heuristic;
            }
            if (local < lowest)
                lowest = local;
            ties += hit;
            below += better;
            equal += same;
        }
    }
    out[0] = lowest;
    out[1] = ties;
    out[2] = below;
    out[3] = equal;
    return 0;
}
