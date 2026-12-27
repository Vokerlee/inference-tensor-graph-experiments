// Host replay by default. Compile with nvcc and pass --cuda only on a device host.
#include "pbqp_dispatch.hpp"
#include "pbqp_packet.hpp"
#ifdef __CUDACC__
#include <tensor_inference_engine/indexed_factors.cuh>
#include <tensor_inference_engine/pairwise_boxes_cuda.hpp>
#endif

constexpr unsigned Length = 1024;
constexpr boxes::Fields fields{
    {9, 9, 9, 3}
};
using Output = std::vector<boxes::Minimum>;

static auto ns(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}

struct Phases {
    std::int64_t prepare = 0, send = 0, execute = 0, receive = 0, merge = 0;
    std::size_t upload = 0, download = 0;
};

#ifdef __CUDACC__
static void check(cudaError_t result)
{
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

struct Workspace {
    void* memory = nullptr;
    static constexpr unsigned capacity = 32u << 20;
    std::size_t next = 0;
    Workspace() = default;
    Workspace(const Workspace&) = delete;

    ~Workspace()
    {
        if (memory)
            cudaFree(memory);
    }

    void init()
    {
        check(cudaFree(nullptr));
        int id;
        check(cudaGetDevice(&id));
        cudaDeviceProp p;
        check(cudaGetDeviceProperties(&p, id));
        int driver, runtime;
        check(cudaDriverGetVersion(&driver));
        check(cudaRuntimeGetVersion(&runtime));
        std::cerr << "GPU " << p.name << " SM " << p.major << '.' << p.minor << " driver " << driver
                  << " runtime " << runtime << '\n';
        const auto start = Clock::now();
        check(cudaMalloc(&memory, capacity));
        std::cerr << "reserved " << capacity << " bytes in " << ns(start, Clock::now()) << " ns\n";
    }

    template<class T>
    T* reserve(std::size_t size)
    {
        next = ((next + 255) / 256) * 256;
        if (next + size * sizeof(T) > capacity)
            throw std::length_error("workspace");
        auto* p = reinterpret_cast<T*>(static_cast<unsigned char*>(memory) + next);
        next += size * sizeof(T);
        return p;
    }

    template<class V>
    auto send(const V& data)
    {
        using T = typename V::value_type;
        auto* p = reserve<T>(data.size());
        check(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};
#else
struct Workspace {
    void* memory = nullptr;
};
#endif

void dense(Workspace& gpu, Work& work, Output& out, Phases& t)
{
    t.upload = work.words.size() * sizeof(Cost) + work.tiles.size() * sizeof(boxes::Tile);
    t.download = out.size() * sizeof(boxes::Minimum);
    const auto a = Clock::now();
    if (gpu.memory) {
#ifdef __CUDACC__
        gpu.next = 0;
        auto* words = gpu.send(work.words);
        auto* tiles = gpu.send(work.tiles);
        auto* dest = gpu.reserve<boxes::Minimum>(out.size());
        check(cudaDeviceSynchronize());
        const auto b = Clock::now();
        check(boxes::launch(words, tiles, out.size(), dest));
        check(cudaDeviceSynchronize());
        const auto c = Clock::now();
        check(cudaMemcpy(out.data(), dest, t.download, cudaMemcpyDeviceToHost));
        t.send = ns(a, b);
        t.execute = ns(b, c);
        t.receive = ns(c, Clock::now());
#endif
    } else {
        for (unsigned j = 0; j < out.size(); j++) {
            out[j] = {INT64_MAX, UINT32_MAX};
            for (unsigned i = 0; i < boxes::threads; i++) {
                const auto local = boxes::lane(work.words.data(), work.tiles[j], i);
                if (local.precedes(out[j]))
                    out[j] = local;
            }
        }
        t.execute = ns(a, Clock::now());
    }
}

template<unsigned K>
Frontier indexed(Workspace& gpu, const Source& source, const Costs& g, const Index& index,
    Phases& t)
{
    const auto start = Clock::now();
    const Queue q(g, index);
    const auto work = split(q, Length);
    const Lookup<K> lookup(source);
    Output out(work.size());
    boxes::validate<30, K>(q.ids, q.packets, work, lookup.table, fields, Length);
    t.upload = sizeof(q.ids) + q.packets.size() * sizeof(Packet) + work.size() * sizeof(Slice) +
        lookup.table.size() * sizeof(Cost);
    t.download = out.size() * sizeof(boxes::Minimum);
    const auto a = Clock::now();
    t.prepare = ns(start, a);
    if (gpu.memory) {
#ifdef __CUDACC__
        gpu.next = 0;
        const boxes::IndexedSearch view{gpu.send(q.ids), gpu.send(q.packets), gpu.send(work),
            gpu.send(lookup.table), fields, Length};
        auto* dest = gpu.reserve<boxes::Minimum>(out.size());
        check(cudaDeviceSynchronize());
        const auto b = Clock::now();
        check(boxes::launch_indexed<30, K>(view, out.size(), dest));
        check(cudaDeviceSynchronize());
        const auto c = Clock::now();
        check(cudaMemcpy(out.data(), dest, t.download, cudaMemcpyDeviceToHost));
        t.send = ns(a, b);
        t.execute = ns(b, c);
        t.receive = ns(c, Clock::now());
#endif
    } else {
        const boxes::IndexedSearch view{q.ids.data(), q.packets.data(), work.data(),
            lookup.table.data(), fields, Length};
        for (unsigned j = 0; j < work.size(); j++) {
            out[j] = {INT64_MAX, UINT32_MAX};
            for (unsigned i = 0; i < boxes::threads; i++) {
                const auto x = boxes::Factors<30, K>::search(view, j, i);
                if (x.precedes(out[j]))
                    out[j] = x;
            }
        }
        t.execute = ns(a, Clock::now());
    }
    const auto end = Clock::now();
    Frontier result;
    for (unsigned j = 0; j < out.size(); j++) {
        const auto [v, key] = out[j];
        const Plan p{key >> 21, (key >> 12) & 511u, (key >> 3) & 511u, key & 7u};
        result[q.packets[work[j].packet].tag].offer(v, p);
    }
    t.merge = ns(end, Clock::now());
    return result;
}

int main(int argc, char** argv)
{
    Workspace gpu;
    if (argc > 1) {
        if (argc != 2 || std::string(argv[1]) != "--cuda")
            return 2;
#ifdef __CUDACC__
        gpu.init();
#else
        throw std::logic_error("CUDA was not compiled");
#endif
    }
    omp_set_dynamic(0);
    const Source model(std::cin);
    auto g = model.fold();
    g.project();
    const Index index(g);
    const auto truth = solve(g, index, 1);
    std::vector<std::string> jobs = {"cpu1", "cpu4", "dense", "id3", "id5", "id6"};
    std::mt19937 rng(29125);
    for (int round = -2; round < (gpu.memory ? 31 : 9); round++) {
        std::shuffle(jobs.begin(), jobs.end(), rng);
        for (const auto& job : jobs) {
            Phases t;
            const auto start = Clock::now();
            Frontier result;
            if (job.starts_with("cpu")) {
                result = solve(g, index, job.back() - '0');
                t.execute = ns(start, Clock::now());
            } else if (job == "dense") {
                Work work(g, index, false, 1, Length, false);
                Output out(work.tiles.size());
                t.prepare = ns(start, Clock::now());
                dense(gpu, work, out, t);
                const auto end = Clock::now();
                work.merge(out);
                result = work.answers;
                t.merge = ns(end, Clock::now());
            } else if (job == "id3") {
                result = indexed<3>(gpu, model, g, index, t);
            } else if (job == "id5") {
                result = indexed<5>(gpu, model, g, index, t);
            } else {
                result = indexed<6>(gpu, model, g, index, t);
            }
            const auto total = ns(start, Clock::now());
            if (result != truth)
                throw std::logic_error("mismatch with verified frontier");
            if (round >= 0)
                std::cout << round << ' ' << job << ' ' << total << ' ' << t.prepare << ' '
                          << t.send << ' ' << t.execute << ' ' << t.receive << ' ' << t.merge << ' '
                          << t.upload << ' ' << t.download << '\n';
        }
    }
}
