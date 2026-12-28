// Full-assignment beam search with one coordinate replacement per step.
// The order within a tie is lexicographic in the physical labels.
#include "pbqp_recombine.cpp"

namespace {

bool less_cost(const Candidate& a, const Candidate& b)
{
    return a.cost < b.cost || (a.cost == b.cost && a.choice < b.choice);
}

using Population = std::vector<Candidate>;

using Domains = std::array<int, T>;

void advance(const Row& row, int i, std::size_t width, Population& beam, Population& pool,
    int allowed)
{
    // Erase the replaced coordinate first. Each distinct context then
    // generates exactly nine distinct completions, including the old one.
    for (auto& x : beam)
        x.choice[i] = 0;
    std::sort(beam.begin(), beam.end(), [](const auto& a, const auto& b) {
        return a.choice < b.choice;
    });
    pool.clear();
    Labels last{};
    for (const auto& prefix : beam) {
        Labels x = prefix.choice;
        if (!pool.empty() && x == last)
            continue;
        last = x;
        Site field = row.unary[i];
        for (int j = 0; j < i; ++j)
            for (int a = 0; a < L; ++a)
                field[a] += row.edge[j][i][x[j]][a];
        for (int j = i + 1; j < T; ++j)
            for (int a = 0; a < L; ++a)
                field[a] += row.edge[i][j][a][x[j]];
        const Cost offset = row.score(x) - field[0];
        for (int a = 0; a < L; ++a) {
            if (!(allowed & (1 << a)))
                continue;
            x[i] = a;
            pool.push_back({x, offset + field[a]});
        }
    }
    if (pool.size() > width) {
        std::nth_element(pool.begin(), pool.begin() + width, pool.end(), less_cost);
        pool.resize(width);
    }
    std::sort(pool.begin(), pool.end(), less_cost);
    beam.swap(pool);
}

// Use precisely the factor-equivalence relation of the exact search.
// Repeated labels must not take up separate slots in the population.
Population start_many(Row& row, Domains& allowed, std::size_t width)
{
    const PrefixSquares model(row);
    std::array<Labels, T> canonical{};
    for (int i = 0; i < T; ++i) {
        for (int a = 0; a < L; ++a) {
            canonical[i][a] = a;
            for (int b = 0; b < a; ++b) {
                if (model.equivalent(i, a, b)) {
                    canonical[i][a] = b;
                    allowed[i] &= ~(1 << a);
                    break;
                }
            }
        }
    }
    Population beam;
    for (int a = 0; a < L; ++a) {
        Labels seed;
        seed.fill(a);
        auto local = row.exchange(row.descend(seed));
        for (int i = 0; i < T; ++i)
            local.choice[i] = canonical[i][local.choice[i]];
        beam.push_back(local);
    }
    std::sort(beam.begin(), beam.end(), less_cost);
    const auto end = std::unique(beam.begin(), beam.end(),
        [](const auto& a, const auto& b) { return a.choice == b.choice; });
    beam.erase(end, beam.end());
    if (beam.size() > width)
        beam.resize(width);
    return beam;
}

int search(Row& row, const Cost* order, const Cost* initial, int width, Cost* out)
{
    Domains allowed;
    allowed.fill((1 << L) - 1);
    Population beam, pool;
    if (initial) {
        Labels x;
        std::copy_n(initial, T, x.begin());
        beam.push_back({x, row.score(x)});
    } else {
        beam = start_many(row, allowed, width);
    }
    out[12] = beam.front().cost;
    out[13] = beam.size();
    for (int sweep = 1; sweep <= 64; ++sweep) {
        const auto previous = beam;
        for (int i = 0; i < T; ++i)
            advance(row, order[i], width, beam, pool, allowed[order[i]]);
        if (sweep == 1)
            out[0] = beam.front().cost;
        if (std::equal(previous.begin(), previous.end(), beam.begin(), beam.end(),
                [](const auto& a, const auto& b) { return a.choice == b.choice; })) {
            out[1] = beam.front().cost;
            out[2] = sweep;
            std::copy_n(beam.front().choice.begin(), T, out + 3);
            return 0;
        }
    }
    return 1;
}

} // namespace

extern "C" int beam_solve(const Cost* tables, const Cost* orders, const Cost* initial,
    Cost* out, int width)
{
    int failed = 0;
#pragma omp parallel for num_threads(4) schedule(dynamic, 1) reduction(| : failed)
    for (int r = 0; r < Channels; ++r) {
        Row row(tables + r * 2997, L);
        failed |= search(row, orders + r * T, initial ? initial + r * T : nullptr,
            width, out + r * 14);
    }
    return failed;
}
