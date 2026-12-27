// Replay one 64x64 residual convolution from a twelve-bit packet.
// Input and output have NHWC order. The packet is little endian.
#include <tensor_inference_engine/scaled_dot64.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

#if defined(WIDE_KERNEL)
using Dot = tensor_inference_engine::ScaledDot64Wide<9>;
constexpr int Samples = 8;
#else
using Dot = tensor_inference_engine::ScaledDot64<9>;
constexpr int Samples = 4;
#endif
constexpr int Lanes = Dot::lanes;
using Bank = std::array<Dot::Block, 64 / Lanes>;
static_assert(sizeof(Bank) == 41472);
constexpr int packetSize = 64 * 9 * (2 + 16 * 12 / 8);
static_assert(std::endian::native == std::endian::little);

// The standard runtime exposes 3,751 labels. The equal-size format
// comparison supplies a full 4,096-row table for every alphabet.
#if defined(FULL_PACKET_TABLE)
constexpr unsigned LabelCount = 4096;
#else
constexpr unsigned LabelCount = 3751;
#endif

// Unpack a layer into 36 KiB of int8 coefficients and 4.5 KiB of
// per-group scales and sums. A quartet is an entire lookup result.
bool unpack(const std::uint8_t* src, const std::int8_t* table, Bank& bank)
{
    const auto* payload = src + 64 * 9 * 2;
    for (int row = 0; row < 64; ++row)
        for (int tap = 0; tap < 9; ++tap) {
            _Float16 step;
            std::memcpy(&step, src + 2 * (row * 9 + tap), 2);
            if (!(step > 0) || !std::isfinite(float(step)))
                return false;
            std::int8_t codes[64];
            for (int i = 0; i < 64; i += 8) {
                unsigned a = payload[0] | ((payload[1] & 15) << 8);
                unsigned b = (payload[1] >> 4) | (payload[2] << 4);
                if (a >= LabelCount || b >= LabelCount)
                    return false;
                std::memcpy(codes + i, table + 4 * a, 4);
                std::memcpy(codes + i + 4, table + 4 * b, 4);
                payload += 3;
            }
            Dot::prepare(bank[row / Lanes][tap], row % Lanes, codes, float(step));
        }
    return payload == src + packetSize;
}

template<bool Padded = true>
float quantize(const float* x, std::uint8_t* padded, int h, int w, int zero)
{
    __m256 peak = _mm256_setzero_ps();
    for (int i = 0; i < h * w * 64; i += 8)
        peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), _mm256_loadu_ps(x + i)));
    float lanes[8];
    _mm256_storeu_ps(lanes, peak);
    float m = *std::max_element(lanes, lanes + 8);
    float step = m == 0 ? 1.f : m / (zero ? 127.f : 255.f);
    auto scale = _mm256_set1_ps(step);
    const auto bytes = _mm256_setr_epi8(0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const int pitch = 64 * (w + (Padded ? 2 : 0));
    if constexpr (Padded) {
        std::memset(padded, zero, pitch);
        std::memset(padded + (h + 1) * pitch, zero, pitch);
    }
    for (int y = 0; y < h; ++y) {
        auto* row = padded + y * pitch;
        if constexpr (Padded) {
            row += pitch;
            std::memset(row, zero, 64);
            std::memset(row + pitch - 64, zero, 64);
            row += 64;
        }
        for (int k = 0; k < w * 64; k += 8) {
            auto values = _mm256_div_ps(_mm256_loadu_ps(x), scale);
            auto integers = _mm256_cvtps_epi32(values);
            auto shifted = _mm256_add_epi32(integers, _mm256_set1_epi32(zero));
            auto z = _mm256_shuffle_epi8(shifted, bytes);
            int lo = _mm256_extract_epi32(z, 0), hi = _mm256_extract_epi32(z, 4);
            std::memcpy(row + k, &lo, 4);
            std::memcpy(row + 4 + k, &hi, 4);
            x += 8;
        }
    }
    return step;
}

void compute(const Bank& bank, const float* bias, int h, int w, float step, int zero,
    const std::uint8_t* padded, float* dst)
{
    Dot::Offsets offsets{};
    for (int tap = 0; tap < 9; ++tap)
        offsets[tap] = 64 * ((tap / 3) * (w + 2) + tap % 3);
    for (int row = 0; row < h; ++row)
        for (int col = 0; col < w; col += Samples) {
            const auto* start = padded + 64 * (row * (w + 2) + col);
            for (int i = 0; i < 64 / Lanes; ++i)
                Dot::run<Samples>(start, offsets, bank[i], bias + Lanes * i, step, zero,
                    dst + Lanes * i, 64);
            dst += Samples * 64;
        }
}

} // namespace

extern "C" int prepare(const std::uint8_t* src, const std::int8_t* table, void* out)
{
    Bank bank;
    if (!unpack(src, table, bank))
        return 1;
    std::memcpy(out, &bank, sizeof(bank));
    return 0;
}

extern "C" int execute(const std::uint8_t* src, const std::int8_t* table, const void* cached,
    const float* bias, int n, int h, int w, int zero, const float* x, std::uint8_t* scratch,
    float* out)
{
    if (n < 1 || w < Samples || w % Samples || w > 768 || h < 1 || h > 768 ||
        (zero != 0 && zero != 128))
        return 2;
    Bank local;
    if (!cached && !unpack(src, table, local))
        return 1;
    const Bank& bank = cached ? *static_cast<const Bank*>(cached) : local;
    for (int i = 0; i < n; ++i) {
        float step = quantize(x, scratch, h, w, zero);
        compute(bank, bias, h, w, step, zero, scratch, out);
        x += 64 * h * w;
        out += 64 * h * w;
    }
    return 0;
}

extern "C" float quantize_input(const float* x, std::uint8_t* out, int h, int w, int zero)
{
    return quantize<false>(x, out, h, w, zero);
}
