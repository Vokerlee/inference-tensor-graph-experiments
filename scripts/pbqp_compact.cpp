// Reconstruct each search guide on the worker that consumes it.
// Payload: integer PBQP table, plus the 36 upper-triangular entries of
// twice the within-site Gram block for each of the nine sites.
#include "pbqp_discovery.cpp"

namespace {

constexpr int Width = PrefixSquares::Width;
constexpr int Rank = PrefixSquares::Rank;
constexpr int Payload = T * Width * (Width + 1) / 2;
using Factor = std::array<std::array<double, Rank>, Rank>;
using Center = std::array<double, Rank>;
using Block = std::array<std::array<double, L>, L>;
using Clouds = std::array<Block, T>;

// Reverse Cholesky using the upper triangle. Simultaneously solve Vq=h.
// An invalid or oversized guide is rejected, never used to certify a cost.
bool triangular(Factor& g, Center& h, double guard)
{
    for (int j = Rank - 1; j >= 0; --j) {
        double d = g[j][j] + guard;
        if (!(d > 0))
            return false;
        g[j][j] = std::sqrt(d);
        double inv = 1. / g[j][j];
        h[j] *= inv;
        for (int i = 0; i < j; ++i)
            g[i][j] *= inv;
        for (int i = 0; i < j; ++i) {
            double x = g[i][j];
            h[i] -= x * h[j];
            for (int k = i; k < j; ++k)
                g[i][k] -= x * g[k][j];
        }
    }
    return true;
}

double volume(Block b, double ridge)
{
    // Product of the Cholesky pivots of I + centered Gram / ridge.
    std::array<double, L> mean{};
    double total = 0;
    for (int a = 0; a < L; ++a) {
        for (double v : b[a])
            mean[a] += v;
        mean[a] /= L;
        total += mean[a];
    }
    total /= L;
    for (int i = 0; i < L; ++i)
        for (int j = i; j < L; ++j)
            b[i][j] = (b[i][j] + total - mean[i] - mean[j]) / ridge + (i == j);
    double det = 1;
    for (int j = L - 1; j >= 0; --j) {
        if (!(b[j][j] > 0))
            return 0;
        det *= b[j][j];
        for (int i = 0; i < j; ++i) {
            double x = b[i][j] / b[j][j];
            for (int k = i; k < j; ++k)
                b[i][k] -= x * b[k][j];
        }
    }
    return det;
}

bool reconstruct(const Cost* graph, const Cost* side, Cost* order, Cost* packed)
{
    double peak = 1;
    for (int k = 0; k < GraphStride; ++k)
        peak = std::max(peak, std::abs(static_cast<double>(graph[k])));
    if (peak > 1e15)
        return false;
    Clouds clouds{};
    double trace = 0, diagonal = 0;
    for (auto& block : clouds) {
        for (int i = 1; i < L; ++i)
            for (int j = i; j < L; ++j)
                block[j][i] = block[i][j] = 0.5 * *side++;
        for (int a = 1; a < L; ++a) {
            trace += block[a][a];
            diagonal = std::max(diagonal, block[a][a]);
            for (double x : block[a])
                trace -= x / L;
        }
    }
    double ridge = std::max(1e-6, trace / (T * L));
    std::array<int, T> rank{};
    std::array<double, T> score{};
    for (int u = 0; u < T; ++u) {
        score[u] = volume(clouds[u], ridge);
        int i = u;
        while (i && score[order[i-1]] < score[u]) {
            order[i] = order[i-1];
            --i;
        }
        order[i] = u;
    }
    Factor g{};
    Center h{};
    for (int i = 0; i < T; ++i) {
        int u = order[i];
        rank[u] = i * Width;
        for (int a = 1; a < L; ++a) {
            int k = rank[u] + a - 1;
            for (int b = a; b < L; ++b)
                g[k][rank[u]+b-1] = clouds[u][a][b];
            h[k] = (graph[u*L+a] - g[k][k]) / 2;
        }
    }
    const Cost* edge = graph + T * L;
    for (int u = 0; u < T; ++u)
        for (int v = u + 1; v < T; ++v, edge += L*L)
            for (int a = 1; a < L; ++a)
                for (int b = 1; b < L; ++b) {
                    int i = rank[u] + a - 1, j = rank[v] + b - 1;
                    g[std::min(i, j)][std::max(i, j)] = 0.5 * edge[a*L+b];
                }
    if (!triangular(g, h, std::max(19., diagonal * 1e-8)))
        return false;
    double cap = std::sqrt(1e15 / peak);
    double high = 1;
    for (int i = 0; i < Rank; ++i) {
        high = std::max(high, std::abs(h[i]));
        for (int j = i; j < Rank; ++j)
            high = std::max(high, std::abs(g[i][j]));
    }
    cap = std::min(cap, 4999999. / high);
    if (!(cap >= 1))
        return false;
    int m = 1;
    while (m < 1024 && 2*m <= cap)
        m *= 2;
    *packed++ = m*m;
    for (double x : h)
        *packed++ = std::llrint(x*m);
    for (const auto& row : g)
        for (double x : row)
            *packed++ = std::llrint(x*m);
    return true;
}

} // namespace

// Output holds the normal 31 search fields and a certified lower bound.
// A negative reciprocal selects the physical-label tie rule of solve_pivot.
extern "C" int solve_compact(const Cost* tables, const Cost* blocks, const Cost* offset,
    Cost* indices, Cost* result, int rows, int workers, int reciprocal)
{
    if (workers < 1 || workers > 4 || rows < 1 || rows > 4096 ||
        reciprocal < -1 || reciprocal > 1000000)
        return 1;
    int failed = 0;
#pragma omp parallel for num_threads(workers) schedule(dynamic, 1) reduction(| : failed)
    for (int r = 0; r < rows; ++r) {
        const Cost* graph = tables + r*GraphStride;
        Cost* order = indices + r*T;
        Cost* out = result + r*33;
        std::array<Cost, PrefixSquares::Stride> guide;
        if (!reconstruct(graph, blocks + r*Payload, order, guide.data())) {
            failed |= 1;
        } else if (reciprocal < 0) {
            int err = solve_order<false>(graph, guide.data(), order, out);
            if (!err) {
                out[31] = out[20];
                out[32] = 0;
            }
            failed |= err;
        } else {
            failed |= limited(graph, guide.data(), order, out, 50000000, true,
                              offset[r], reciprocal);
        }
    }
    return failed;
}
