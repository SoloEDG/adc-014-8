#include "reduce.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
#if defined(__aarch64__)
    std::cout << "vector_width_float=4 (contiguous SIMD for stride 1, "
                 "single-float strided loads)\n";
#else
    std::cout << "vector_width_float=1 (scalar fallback)\n";
#endif
    using Fn = adc014::StridedReduction (*)(std::span<const float>,
                                            const adc014::StridedView&);
    for (std::size_t count : {15u, 257u, 4097u, 1u << 20}) {
        const auto values = adc014::workload(count);
        const std::span<const float> storage(values);
        for (std::size_t stride : {1u, 2u, 4u, 16u}) {
            for (std::size_t offset : {0u, 1u, 3u}) {
                if (offset > count) continue;
                const std::size_t length =
                    offset >= count ? 0 : (count - 1 - offset) / stride + 1;
                const adc014::StridedView view{offset, length, stride};
                const auto expected = adc014::reference_strided(storage, view);
                if (expected.first_illegal != length)
                    throw std::runtime_error("benchmark view should be fully legal");
                for (auto [name, fn] :
                     {std::pair{"reference_strided",
                                Fn(adc014::reference_strided)},
                      {"reduce_strided", Fn(adc014::reduce_strided)},
                      {"reduce_strided_packed",
                       Fn(adc014::reduce_strided_packed)}}) {
                    const auto check = fn(storage, view);
                    if (check.first_illegal != expected.first_illegal)
                        throw std::runtime_error("illegal index mismatch");
                    if (fn == adc014::reduce_strided_packed) {
                        if (std::abs(check.sum - expected.sum) >
                            1e-4 + 1e-5 * std::abs(expected.sum))
                            throw std::runtime_error("packed result outside tolerance");
                    } else if (check.sum != expected.sum) {
                        throw std::runtime_error("result differs from reference");
                    }
                    const int repetitions = length < 128 ? 10000
                                           : length < 10000 ? 1000 : 20;
                    double best_ns = 1e12;
                    volatile double checksum = 0;
                    for (int run = 0; run < 9; ++run) {
                        const auto start = std::chrono::steady_clock::now();
                        for (int repeat = 0; repeat < repetitions; ++repeat) {
                            const auto r = fn(storage, view);
                            checksum = checksum + r.sum;
                        }
                        const auto stop = std::chrono::steady_clock::now();
                        if (run) best_ns = std::min(best_ns,
                            std::chrono::duration<double, std::nano>(
                                stop - start).count() / repetitions);
                    }
                    std::cout << "n=" << count << " stride=" << stride
                              << " offset=" << offset << " length=" << length
                              << " " << name
                              << " best_ns_per_call=" << best_ns
                              << " checksum=" << checksum << "\n";
                }
            }
        }
    }
}
