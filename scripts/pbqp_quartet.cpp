// Stream a shared patch matrix and 64 output fields to a fixed-size row solver.
#include <tensor_inference_engine/quartet_minimum.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Op = tensor_inference_engine::QuartetMinimum;
constexpr int K = 576;
constexpr int N = 64;
constexpr int Taps = 9;
using Row = std::array<double, K>;
using Gram = std::vector<Row>;
using Codes = std::array<int, K>;
using Steps = std::array<double, Taps>;
using Clock = std::chrono::steady_clock;
static_assert(std::endian::native == std::endian::little && sizeof(int) == 4);

template<typename T>
void read(T& object)
{
    if (!std::cin.read(reinterpret_cast<char*>(&object), sizeof(object)))
        throw std::invalid_argument("truncated quartet instance");
}

enum class Domain {
    Dense,
    Sparse,
    Union,
    Frozen,
    Narrow,
    Wide,
    All,
    Tree,
    Count,
    Pair12,
    Ball,
    Int4,
};

// Exhaustive control: same factorization and prefix sums, all last-coordinate
// candidates. Avoid materializing the full edge table in both algorithms.
Op::Result enumerate(const Op& op)
{
    Op::Result best;
    const auto& q = op.q;
    const auto& b = op.b;
    for (int a = -3; a <= 3; ++a) {
        double ca = a * (a * q[0][0] + 2 * b[0]);
        for (int d = -3; d <= 3; ++d) {
            double cd = ca + d * (d * q[1][1] + 2 * (b[1] + a * q[1][0]));
            double l2 = b[2] + a * q[2][0] + d * q[2][1];
            double l3 = b[3] + a * q[3][0] + d * q[3][1];
            for (int e = -3; e <= 3; ++e) {
                double ce = cd + e * (e * q[2][2] + 2 * l2);
                double field = l3 + e * q[3][2];
                for (int f = -3; f <= 3; ++f)
                    best.consider({a, d, e, f}, ce + f * (f * q[3][3] + 2 * field));
            }
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = i + 1; j < 4; ++j)
            for (int a = -7; a <= 7; ++a) {
                double field = b[j] + a * q[j][i];
                double ca = a * (a * q[i][i] + 2 * b[i]);
                for (int d = -7; d <= 7; ++d) {
                    Op::Code v{};
                    v[i] = a;
                    v[j] = d;
                    best.consider(v, ca + d * (d * q[j][j] + 2 * field));
                }
            }
    return best;
}

Op::Result solve(const Op& op, Domain domain)
{
    if (domain == Domain::All)
        return enumerate(op);
    if (domain == Domain::Dense)
        return op.dense<-4, 3>();
    if (domain == Domain::Narrow)
        return op.dense<-3, 3>();
    if (domain == Domain::Int4)
        return op.dense<-8, 7>();
    if (domain == Domain::Wide)
        return op.dense<-7, 7>();
    auto result = op.sparse<7>();
    if (domain == Domain::Union) {
        auto dense = op.dense<-3, 3>();
        result.consider(dense.code, dense.cost);
    }
    return result;
}

// The continuous suffix can match its remaining triangular residual
// exactly. Select one scalar or quartet, then update the suffix target.
struct Visits {
    unsigned prefixes = 0;
    unsigned leaves = 0;
};

template<bool Count, int Dense = 3, int Wide = 7, int Budget = 4 * Wide, class Matrix>
Op::Code bounded(const Matrix& upper, const Row& residual, double scale, int p, Visits& visits)
{
    tensor_inference_engine::TriangularQuartet local{};
    for (int i = 0; i < 4; ++i) {
        local.target[i] = residual[p + i];
        for (int j = i; j < 4; ++j)
            local.upper[i][j] = scale * upper[p + i][p + j];
    }
    const auto result = local.minimum<Dense, Wide, Count, Budget>();
    if constexpr (Count) {
        visits.prefixes += result.prefixes;
        visits.leaves += result.leaves;
    }
    return result.best.code;
}

template<class Matrix>
int feedback(const Matrix& upper, Row residual, const Steps& scales, Codes& x, Domain domain,
    int block, Visits& visits)
{
    int updates = 0;
    for (int p = 0; p < K; p += block) {
        const double scale = scales[p / N];
        Op::Code code{};
        if (block == 1) {
            double ideal = residual[p] / (scale * upper[p][p]);
            code[0] = static_cast<int>(std::nearbyint(std::clamp(ideal, -4., 3.)));
        } else if (domain == Domain::Ball) {
            code = bounded<false, 8, 8, 8>(upper, residual, scale, p, visits);
        } else if (domain == Domain::Pair12) {
            code = bounded<false, 0, 12>(upper, residual, scale, p, visits);
        } else if (domain == Domain::Tree || domain == Domain::Count) {
            code = domain == Domain::Count ? bounded<true>(upper, residual, scale, p, visits)
                                           : bounded<false>(upper, residual, scale, p, visits);
        } else {
            Op local{};
            for (int i = 0; i < 4; ++i) {
                for (int k = 0; k < 4; ++k) {
                    const double a = upper[p + i][p + k];
                    local.b[i] -= a * residual[p + k] / scale;
                    for (int j = 0; j < 4; ++j)
                        local.q[i][j] += a * upper[p + j][p + k];
                }
            }
            code = solve(local, domain).code;
        }
        bool changed = false;
        for (int j = 0; j < block; ++j) {
            changed |= x[p + j] != code[j];
            x[p + j] = code[j];
            double value = scale * code[j];
            for (int k = p + j; k < K; ++k)
                residual[k] -= value * upper[p + j][k];
        }
        updates += changed;
    }
    return updates;
}

int refine(const Gram& gram, const Row& cross, const Steps& scales, Codes& x, Domain domain,
    int passes)
{
    // Maintain H w - b. All four entries of a quartet use the same scale.
    Row field;
    for (int i = 0; i < K; ++i)
        field[i] = -cross[i];
    auto add = [&](int i, double change) {
        for (int j = 0; j < K; ++j)
            field[j] += change * gram[i][j];
    };
    for (int i = 0; i < K; ++i)
        if (x[i])
            add(i, scales[i / N] * x[i]);

    // Freeze the family, not the two positions. A representable
    // alias belongs to the dense family, matching the packet encoder.
    std::array<Domain, K / 4> domains;
    domains.fill(domain);
    if (domain == Domain::Frozen) {
        for (int i = 0; i < K; i += 4) {
            bool dense = std::all_of(x.begin() + i, x.begin() + i + 4,
                [](int value) { return std::abs(value) <= 3; });
            domains[i / 4] = dense ? Domain::Narrow : Domain::Sparse;
        }
    }

    int updates = 0;
    for (int pass = 0; pass < passes; ++pass) {
        int start = updates;
        for (int k = 0; k < K; k += 4) {
            int p = (pass % 2 == 0) ? k : K - 4 - k;
            const double scale = scales[p / N];
            Op local{};
            for (int i = 0; i < 4; ++i) {
                local.b[i] = field[p + i] / scale;
                for (int j = 0; j < 4; ++j) {
                    local.q[i][j] = gram[p + i][p + j];
                    local.b[i] -= local.q[i][j] * x[p + j];
                }
            }
            const auto best = solve(local, domains[p / 4]);
            bool changed = false;
            for (int j = 0; j < 4; ++j)
                if (int delta = best.code[j] - x[p + j]) {
                    changed = true;
                    add(p + j, scale * delta);
                    x[p + j] = best.code[j];
                }
            updates += changed;
        }
        if (start == updates)
            break;
    }
    return updates;
}

} // namespace

// Fixed-shape in-process entry for the two image decoders. Keep the
// caller's upper factor in place. Copy only a worker's current row.
extern "C" int select_quartets(const double* upper, const double* rhs, const double* steps,
    int* codes, int workers, int strategy)
{
    struct Factor {
        const double* data;

        const double* operator[](int i) const noexcept { return data + K * i; }
    };

    constexpr Domain methods[] = {Domain::All, Domain::Union, Domain::Tree, Domain::Ball};
    if (!upper || !rhs || !steps || !codes || workers < 1 || workers > N || strategy < 0 ||
        strategy > 3)
        return -1;
    const Factor matrix{upper};
    for (int i = 0; i < K; ++i)
        if (!(matrix[i][i] > 0) || !std::isfinite(matrix[i][i]))
            return -2;
    for (int i = 0; i < N * Taps; ++i)
        if (!(steps[i] > 0) || !std::isfinite(steps[i]))
            return -3;
    int updates = 0;
#pragma omp parallel for schedule(static) num_threads(workers) reduction(+ : updates)
    for (int i = 0; i < N; ++i) {
        Row target;
        Steps scales;
        Codes row;
        std::copy_n(rhs + i * K, K, target.begin());
        std::copy_n(steps + i * Taps, Taps, scales.begin());
        std::copy_n(codes + i * K, K, row.begin());
        Visits visits;
        updates += feedback(matrix, target, scales, row, methods[strategy], 4, visits);
        std::copy_n(row.begin(), K, codes + i * K);
    }
    return updates;
}

int main(int argc, char** argv)
{
    if (argc != 4)
        throw std::invalid_argument("expected domain, pass count and threads");
    std::string mode(argv[1]);
    const bool scalar = mode == "scalar-dense";
    const bool triangular = scalar || mode.starts_with("block-");
    if (triangular)
        mode = mode.substr(mode.find('-') + 1);
    Domain domain;
    if (triangular && mode == "pair12")
        domain = Domain::Pair12;
    else if (triangular && mode == "ball")
        domain = Domain::Ball;
    else if (triangular && mode == "tree")
        domain = Domain::Tree;
    else if (triangular && mode == "count")
        domain = Domain::Count;
    else if (mode == "dense")
        domain = Domain::Dense;
    else if (mode == "sparse")
        domain = Domain::Sparse;
    else if (mode == "hybrid")
        domain = Domain::Union;
    else if (mode == "frozen")
        domain = Domain::Frozen;
    else if (mode == "enumerate")
        domain = Domain::All;
    else if (triangular && mode == "int4")
        domain = Domain::Int4;
    else if (mode == "wide")
        domain = Domain::Wide;
    else
        throw std::invalid_argument("unknown quartet domain");
    int passes = std::stoi(argv[2]), threads = std::stoi(argv[3]);
    if (passes < 1 || passes > 64 || threads < 1 || threads > N)
        throw std::invalid_argument("invalid work range");
    Gram gram(K);
    std::vector<Row> cross(N);
    std::vector<Steps> scales(N);
    std::vector<Codes> codes(N);
    for (auto& row : gram)
        read(row);
    for (auto& row : cross)
        read(row);
    for (auto& row : scales)
        read(row);
    for (auto& row : codes)
        read(row);
    if (std::cin.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("trailing bytes in quartet instance");
    for (int i = 0; i < K; ++i) {
        if (gram[i][i] < 0 || (triangular && gram[i][i] == 0))
            throw std::invalid_argument("negative diagonal");
        for (int j = 0; j < K; ++j)
            if ((triangular ? i > j && gram[i][j] != 0 : gram[i][j] != gram[j][i]) ||
                !std::isfinite(gram[i][j]))
                throw std::invalid_argument("invalid patch gram");
    }
    const int limit = (domain == Domain::Ball || domain == Domain::Int4) ? 8
        : domain == Domain::Pair12                                       ? 12
                                                                         : 7;
    for (int i = 0; i < N; ++i) {
        for (double s : scales[i])
            if (!(s > 0) || !std::isfinite(s))
                throw std::invalid_argument("invalid step");
        for (int j = 0; j < K; ++j)
            if (!std::isfinite(cross[i][j]) || codes[i][j] < -limit || codes[i][j] > limit)
                throw std::invalid_argument("invalid initial field or code");
    }
    std::vector<int> cpus(threads, -1);
    std::array<Visits, N> visits{};
    omp_set_dynamic(0);
    int updates = 0;
    auto start = Clock::now();
#pragma omp parallel num_threads(threads) reduction(+ : updates)
    {
        cpus[omp_get_thread_num()] = sched_getcpu();
#pragma omp for schedule(static)
        for (int i = 0; i < N; ++i)
            updates += triangular
                ? feedback(gram, cross[i], scales[i], codes[i], domain, scalar ? 1 : 4, visits[i])
                : refine(gram, cross[i], scales[i], codes[i], domain, passes);
    }
    auto elapsed =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    std::cerr << elapsed << ' ' << updates;
    for (int cpu : cpus)
        std::cerr << ' ' << cpu;
    if (domain == Domain::Count) {
        std::uint64_t nodes = 0, leaves = 0;
        for (const auto& row : visits) {
            nodes += row.prefixes;
            leaves += row.leaves;
        }
        std::cerr << ' ' << nodes << ' ' << leaves;
    }
    std::cerr << '\n';
    for (const auto& row : codes)
        std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
}
