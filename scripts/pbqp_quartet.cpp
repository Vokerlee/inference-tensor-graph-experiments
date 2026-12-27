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

template <typename T> void read(T &object) {
  if (!std::cin.read(reinterpret_cast<char *>(&object), sizeof(object)))
    throw std::invalid_argument("truncated quartet instance");
}

enum class Domain { Dense, Sparse, Union, Wide };

Op::Result solve(const Op &op, Domain domain) {
  if (domain == Domain::Dense)
    return op.dense<-4, 3>();
  if (domain == Domain::Wide)
    return op.dense<-7, 7>();
  auto result = op.sparse<7>();
  if (domain == Domain::Union) {
    auto dense = op.dense<-3, 3>();
    result.consider(dense.code, dense.cost);
  }
  return result;
}

int refine(const Gram &gram, const Row &cross, const Steps &scales, Codes &x,
           Domain domain, int passes) {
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
      const auto best = solve(local, domain);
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

int main(int argc, char **argv) {
  if (argc != 4)
    throw std::invalid_argument("expected domain, pass count and threads");
  const std::string mode(argv[1]);
  Domain domain;
  if (mode == "dense")
    domain = Domain::Dense;
  else if (mode == "sparse")
    domain = Domain::Sparse;
  else if (mode == "hybrid")
    domain = Domain::Union;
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
  for (auto &row : gram)
    read(row);
  for (auto &row : cross)
    read(row);
  for (auto &row : scales)
    read(row);
  for (auto &row : codes)
    read(row);
  if (std::cin.peek() != std::char_traits<char>::eof())
    throw std::invalid_argument("trailing bytes in quartet instance");
  for (int i = 0; i < K; ++i) {
    if (gram[i][i] < 0)
      throw std::invalid_argument("negative diagonal");
    for (int j = 0; j < K; ++j)
      if (gram[i][j] != gram[j][i] || !std::isfinite(gram[i][j]))
        throw std::invalid_argument("invalid patch gram");
  }
  for (int i = 0; i < N; ++i) {
    for (double s : scales[i])
      if (!(s > 0) || !std::isfinite(s))
        throw std::invalid_argument("invalid step");
    for (int j = 0; j < K; ++j)
      if (!std::isfinite(cross[i][j]) || codes[i][j] < -7 || codes[i][j] > 7)
        throw std::invalid_argument("invalid initial field or code");
  }
  std::vector<int> cpus(threads, -1);
  omp_set_dynamic(0);
  int updates = 0;
  auto start = Clock::now();
#pragma omp parallel num_threads(threads) reduction(+ : updates)
  {
    cpus[omp_get_thread_num()] = sched_getcpu();
#pragma omp for schedule(static)
    for (int i = 0; i < N; ++i)
      updates += refine(gram, cross[i], scales[i], codes[i], domain, passes);
  }
  auto elapsed =
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start)
          .count();
  std::cerr << elapsed << ' ' << updates;
  for (int cpu : cpus)
    std::cerr << ' ' << cpu;
  std::cerr << '\n';
  for (const auto &row : codes)
    std::cout.write(reinterpret_cast<const char *>(row.data()), sizeof(row));
}
