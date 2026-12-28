// Compare the same triangular search with and without saved continuations.
#include "pbqp_pivot.cpp"
#include <chrono>
#include <memory>

namespace {

struct Frame {
    Site cost;
    int next;
};

// A suspended task keeps one frame per visited level, never the search tree.
struct Continuation {
    PrefixSquares::Cursor path;
    std::array<Frame, T> stack;
    Cost base;
    int level = 0;
    bool entering = true;

    explicit Continuation(const Permuted& problem, const Candidate& initial)
        : path{{}, initial}, base(problem.initial)
    {
    }

    void expand(const Permuted& p)
    {
        auto& frame = stack[level];
        frame.next = 0;
        frame.cost = p.linear[level];
        auto axis = p.origin[level];
        for (int j = 0; j < level; ++j) {
            int b = path.x[j];
            for (int k = 0; k < Permuted::Width; ++k)
                axis[k] += p.vectors[j][b][level][k];
            for (int a = 0; a < L; ++a)
                frame.cost[a] += p.pair[j][level][b][a];
        }
        Cost fixed = base + p.inner(axis, axis);
        for (Cost& bound : frame.cost)
            bound += fixed;
        ++path.nodes;
    }

    // Stop only immediately before an expansion. A proof reached on
    // the last permitted expansion counts without an extra dispatch.
    [[gnu::noinline]] bool advance(const Permuted& p, Cost allowance)
    {
        while (level >= 0) {
            if (entering) {
                if (!allowance)
                    return false;
                --allowance;
                expand(p);
                entering = false;
            }
            auto& frame = stack[level];
            if (frame.next == L) {
                --level;
                continue;
            }
            int a = frame.next++;
            if (!(p.active[level] & (1 << a)))
                continue;
            Cost bound = frame.cost[a];
            if (bound > p.scale * path.best.cost || bound == p.scale * p.incumbent)
                continue;
            path.x[level] = a;
            if (level+1 < T) {
                ++level;
                base = bound;
                entering = true;
                continue;
            }
            Labels x{};
            for (int j = 0; j < T; ++j)
                x[p.order[j]] = path.x[j];
            if (bound < p.scale * path.best.cost || x < path.best.choice)
                path.best = {x, bound / p.scale};
        }
        return true;
    }
};

struct Search {
    Row row;
    Permuted problem;
    alignas(64) Continuation state;

    Search(const Cost* data, const Row& source, const Cost* order)
        : row(data, L), problem(row, order, source.best.cost), state(problem, source.best)
    {
        for (int i = 0; i < T; ++i) {
            int u = order[i];
            row.unary[i] = source.unary[u];
            for (int j = i+1; j < T; ++j) {
                int v = order[j];
                if (u < v)
                    row.edge[i][j] = source.edge[u][v];
                else
                    for (int a = 0; a < L; ++a)
                        for (int b = 0; b < L; ++b)
                            row.edge[i][j][a][b] = source.edge[v][u][b][a];
            }
        }
    }
};

using Bank = std::vector<std::unique_ptr<Search>>;
using Clock = std::chrono::steady_clock;

struct Visit {
    Cost order;
    Cost length;
};

using Program = std::array<std::vector<Visit>, 4>;

int race(Bank& jobs, const Program& plan)
{
    std::atomic<int> proof{-1};
#pragma omp parallel for schedule(static, 1) num_threads(4)
    for (int lane = 0; lane < 4; ++lane) {
        for (auto [j, amount] : plan[lane]) {
            auto& job = *jobs[j];
            while (amount > 0 && proof.load(std::memory_order_relaxed) < 0) {
                Cost slice = std::min<Cost>(128, amount);
                if (job.state.advance(job.problem, slice)) {
                    int unset = -1;
                    proof.compare_exchange_strong(unset, j, std::memory_order_relaxed);
                    break;
                }
                amount -= slice;
            }
            if (proof.load(std::memory_order_relaxed) >= 0)
                break;
        }
    }
    return proof.load();
}

// Save the expansion count even for interrupted orders.
bool report(const Search& job, const Row& original, Cost* record)
{
    const auto& path = job.state.path;
    record[0] = path.nodes;
    record[1] = path.best.cost;
    std::copy_n(path.best.choice.begin(), T, record+2);
    return path.best.cost == original.score(path.best.choice);
}

} // namespace

// Modes 0..3 finish every order on one thread. Modes 4 and 5 stop
// at one proof, respectively a single search and four active workers.
extern "C" int run_visits(const Cost* data, const Cost* guides, const Cost* orders,
    const Cost* tape, Cost* records, Cost* metrics, int count, int visits, int mode)
{
    if (count < 1 || count > 33 || mode < 0 || mode > 5 || visits < 0)
        return 1;
    Program program;
    std::vector<int> owners(count, -1);
    for (int i = 0; i < visits; ++i) {
        auto [lane, id, quota] = std::array<Cost, 3>{tape[3*i], tape[3*i+1], tape[3*i+2]};
        if (lane < 0 || lane >= 4 || id < 0 || id >= count || quota < 1
            || (owners[id] >= 0 && owners[id] != lane))
            return 1;
        owners[id] = lane;
        program[lane].push_back({id, quota});
    }
    if (mode == 5 && (program[0].empty() || program[0][0].order != 0
                      || program[0][0].length < 400000000))
        return 1;
    Row source(data, L);
    std::array<Cost, 31> initial{};
    source.run(initial.data(), 4);
    Bank jobs;
    for (int i = 0; i < count; ++i) {
        const Cost* permutation = orders + T*i;
        const Cost* guide = guides + PrefixSquares::Stride*i;
        int seen = 0;
        for (int j = 0; j < T; ++j) {
            if (permutation[j] < 0 || permutation[j] >= T)
                return 1;
            seen |= 1 << permutation[j];
        }
        if (seen != (1<<T)-1 || *guide < 1 || *guide > 1048576)
            return 1;
        Cost cap = 1000000000000000LL / (*guide);
        if (!std::all_of(data, data+GraphStride, [=](Cost x) { return x >= -cap && x <= cap; }))
            return 1;
        auto job = std::make_unique<Search>(data, source, permutation);
        if (!job->problem.prepare(guide, true, 0))
            return 1;
        job->problem.fold();
        job->state.base = job->problem.initial;
        jobs.push_back(std::move(job));
    }

    auto start = Clock::now();
    int winner = 0;
    Cost changes = 0;
    if (mode == 5) {
        winner = race(jobs, program);
    } else if (mode == 3) {
        // Exactly the same 128-prefix calls as mode 2, interleaved by order.
        int pending = count;
        while (pending) {
            for (auto& job : jobs) {
                if (job->state.level < 0)
                    continue;
                if (job->state.advance(job->problem, 128))
                    --pending;
                ++changes;
            }
        }
    } else {
        for (auto& job : jobs) {
            if (mode == 0) {
                auto& p = job->problem;
                p.search<false>(0, p.initial, job->state.path, nullptr);
            } else {
                Cost quota = mode == 2 ? 128 : Infinity;
                do {
                    ++changes;
                } while (!job->state.advance(job->problem, quota));
            }
        }
    }
    auto elapsed = Clock::now() - start;
    if (winner < 0)
        return 1;
    metrics[0] = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    metrics[1] = winner;
    metrics[2] = changes;
    metrics[3] = sizeof(Continuation);
    for (int i = 0; i < count; ++i)
        if (!report(*jobs[i], source, records+11*i))
            return 1;
    return 0;
}
