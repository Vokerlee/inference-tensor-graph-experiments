// Time the 38-bit sender, the receiver and both ends, with no wire delay.
// Inputs and outputs contain one byte per request, packet or kernel ID.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using Byte = std::uint8_t;
using Buffer = std::vector<Byte>;
using Word = std::array<Byte, 12>;

Buffer load(const std::string& path)
{
    std::ifstream input(path, std::ios::binary);
    assert(input.is_open());
    return Buffer(std::istreambuf_iterator<char>(input), {});
}

unsigned half(const Buffer& data, unsigned at)
{
    return data[at] | (unsigned(data[at+1]) << 8);
}

struct Source {
    Buffer data;
    unsigned base;

    explicit Source(const std::string& path) : data(load(path)), base(8+32*half(data, 6))
    {
        assert(data[4] == 12 && data[5] == 3 && base < data.size());
    }

    template<class Emit>
    void run(const Word& masks, Emit emit) const
    {
        unsigned state = 0, read = 0;
        std::array<unsigned, 4> recent{};
        for (unsigned i = 0; i < 12; ++i) {
            while (read < std::min(i+4, 12u)) {
                unsigned pos = 8+4*(8*state+masks[read]);
                state = half(data, pos);
                recent[read%4] = base+half(data, pos+2);
                ++read;
            }
            unsigned rank = 0;
            for (unsigned j = read-1; j > i; --j)
                rank = data[recent[j%4]+2*rank];
            emit(i, data[recent[i%4]+2*rank+1]);
        }
    }
};

struct Receiver {
    Buffer data;
    std::array<unsigned, 12> offsets{};

    explicit Receiver(const std::string& path) : data(load(path))
    {
        assert(data[4] == 12 && data[5] == 1);
        unsigned pos = 18, states = 1;
        for (int i = 0; i < 12; ++i) {
            offsets[i] = pos;
            unsigned end = pos+2*(states << data[6+i]);
            assert(end <= data.size());
            states = 1;
            for (; pos < end; pos += 2)
                states = std::max(states, 1u+data[pos+1]);
        }
        assert(pos == data.size() && states == 1);
    }

    Byte next(unsigned i, unsigned& state, Byte symbol) const
    {
        auto pos = offsets[i]+2*((state << data[6+i])+symbol);
        state = data[pos+1];
        return data[pos];
    }
};

struct Direct {
    std::vector<std::uint16_t> table;

    explicit Direct(int count) : table(12*2*8+count*8)
    {
        for (auto& x : table)
            std::cin >> x;
    }

    void run(const Word& masks, Word& path) const
    {
        unsigned layout = 0;
        for (int i = 0; i < 12; ++i) {
            auto value = table[(2*i+layout)*8+masks[i]];
            int j = i;
            while (value >= 128)
                value = table[12*2*8+(value-128)*8+masks[++j]];
            path[i] = value >> 1;
            layout = value & 1;
        }
    }
};

int main(int argc, char** argv)
{
    assert(argc == 3);
    Source source(argv[1]);
    Receiver receiver(argv[2]);
    int count, nodes;
    std::cin >> count >> nodes;
    assert(count > 0 && nodes >= 0);
    Direct direct(nodes);
    std::vector<Word> words(count), packets(count), routes(count), output(count);
    for (int k = 0; k < count; ++k)
        for (auto* row : {&words[k], &packets[k], &routes[k]})
            for (auto& x : *row) {
                unsigned value;
                std::cin >> value;
                assert(std::cin && value < 256);
                x = value;
            }

    std::array<int, 4> order{0, 1, 2, 3};
    std::mt19937 rng(50912);
    using Clock = std::chrono::steady_clock;
    std::cout << "round,method,elapsed_ns,sum\n";
    for (int r = -5; r < 31; ++r) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int id : order) {
            auto start = Clock::now();
            if (id == 0) {
                for (int k = 0; k < count; ++k)
                    direct.run(words[k], output[k]);
            } else if (id == 1) {
                for (int k = 0; k < count; ++k)
                    source.run(words[k], [&](unsigned i, Byte b) { output[k][i] = b; });
            } else if (id == 2) {
                for (int k = 0; k < count; ++k) {
                    unsigned state = 0;
                    for (int i = 0; i < 12; ++i)
                        output[k][i] = receiver.next(i, state, packets[k][i]);
                }
            } else {
                for (int k = 0; k < count; ++k) {
                    unsigned state = 0;
                    source.run(words[k], [&](unsigned i, Byte b) {
                        output[k][i] = receiver.next(i, state, b);
                    });
                }
            }
            auto elapsed = Clock::now()-start;
            assert(output == (id == 1 ? packets : routes));
            unsigned sum = 0;
            for (const auto& row : output)
                for (Byte b : row)
                    sum = 31*sum+b;
            if (r >= 0)
                std::cout << r << ',' << id << ','
                          << std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
                          << ',' << sum << '\n';
        }
    }
}
