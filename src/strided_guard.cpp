#include "reduce.hpp"
#include <cmath>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

namespace adc014 {
namespace {
// The checked strided path must be bit-identical to the element-wise
// reference; the repacking path only needs the project's numeric tolerance.
void check_strided(std::span<const float> storage, const StridedView& view) {
    const auto ref = reference_strided(storage, view);
    const auto fast = reduce_strided(storage, view);
    const auto packed = reduce_strided_packed(storage, view);
    if (fast.first_illegal != ref.first_illegal || fast.sum != ref.sum)
        throw std::runtime_error("strided reduction diverged from reference");
    if (packed.first_illegal != ref.first_illegal)
        throw std::runtime_error("packed reduction reports different illegal index");
    if (std::abs(packed.sum - ref.sum) > 1e-4 + 1e-5 * std::abs(ref.sum))
        throw std::runtime_error("packed reduction outside tolerance");
}
}  // namespace

void strided_guard_check() {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("page size unavailable");
    const auto page_bytes = static_cast<std::size_t>(page);
    const std::size_t per_page = page_bytes / sizeof(float);

    // Fixture A: one readable page immediately followed by a PROT_NONE page.
    void* mem2 = mmap(nullptr, page_bytes * 2,
                      PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem2 == MAP_FAILED) throw std::runtime_error("mmap failed");
    auto* boundary = static_cast<char*>(mem2) + page_bytes;
    if (mprotect(boundary, page_bytes, PROT_NONE) != 0) {
        munmap(mem2, page_bytes * 2);
        throw std::runtime_error("mprotect failed");
    }
    float* readable = static_cast<float*>(mem2);
    for (std::size_t i = 0; i < per_page; ++i)
        readable[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 4.0f;

    // Short strides: every legal end position up to the guard boundary, with
    // vector chunks, tails and empty columns. A contiguous vector load at the
    // final chunk would touch the PROT_NONE page; per-lane loads must not.
    for (std::size_t stride : {1u, 2u, 3u, 5u}) {
        for (std::size_t tail = 0; tail <= 8; ++tail) {
            const std::size_t max_index = per_page - tail;
            for (std::size_t length = 0; length <= 16; ++length) {
                if (length && (length - 1) * stride > max_index) break;
                const std::size_t offset = max_index - (length ? (length - 1) * stride : 0);
                check_strided(std::span<const float>(readable, per_page),
                              StridedView{offset, length, stride});
            }
        }
    }
    // Empty column placed exactly at the unreadable boundary.
    check_strided(std::span<const float>(readable, per_page),
                  StridedView{per_page, 0, 1});
    // Over-long views: the first illegal logical position is reported without
    // any load at or beyond the boundary.
    for (std::size_t stride : {1u, 2u, 4u, 7u}) {
        const std::size_t length = per_page / stride + 3;
        const auto ref = reference_strided(
            std::span<const float>(readable, per_page),
            StridedView{0, length, stride});
        if (ref.first_illegal != (per_page + stride - 1) / stride)
            throw std::runtime_error("unexpected first illegal index");
        check_strided(std::span<const float>(readable, per_page),
                      StridedView{0, length, stride});
        if (per_page > 4)
            check_strided(std::span<const float>(readable, per_page),
                          StridedView{per_page - 4, length, stride});
    }
    munmap(mem2, page_bytes * 2);

    // Fixture B: readable page, PROT_NONE page, second readable page. Strides
    // span whole page fractions while every dereferenced element stays on a
    // mapped page; the two regions also host interleaved column views.
    void* mem3 = mmap(nullptr, page_bytes * 3,
                      PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (mem3 == MAP_FAILED) throw std::runtime_error("mmap failed");
    if (mprotect(static_cast<char*>(mem3) + page_bytes, page_bytes,
                 PROT_NONE) != 0) {
        munmap(mem3, page_bytes * 3);
        throw std::runtime_error("mprotect failed");
    }
    float* upper = static_cast<float*>(mem3);
    float* lower = static_cast<float*>(mem3) + 2 * per_page;
    for (std::size_t i = 0; i < per_page; ++i) {
        upper[i] = static_cast<float>(i % 13) / 2.0f;
        lower[i] = -static_cast<float>(i % 7) / 3.0f;
    }
    const std::span<const float> upper_span(upper, per_page);
    const std::span<const float> lower_span(lower, per_page);
    const std::size_t big_strides[] = {per_page / 2, per_page / 3,
                                       per_page / 4, per_page - 1};
    for (std::size_t stride : big_strides) {
        if (stride == 0) continue;
        // Two columns of the same backing array, each ending close to a page
        // boundary, interleaved call by call to prove views do not pollute
        // one another.
        StridedView column_a{per_page - stride - 1, 2, stride};
        StridedView column_b{per_page - 2 * stride, 2, stride};
        if (column_b.offset + column_b.stride >= per_page)
            column_b = StridedView{per_page - stride, 1, stride};
        StridedView lower_view{per_page - stride - 1, 2, stride};
        for (int round = 0; round < 3; ++round) {
            check_strided(upper_span, column_a);
            check_strided(lower_span, lower_view);
            check_strided(upper_span, column_b);
            check_strided(upper_span, StridedView{per_page, 0, stride});
            check_strided(lower_span, StridedView{per_page, 0, stride});
        }
        // Same backing storage, different stride on every call.
        check_strided(upper_span, StridedView{0, 8, stride});
        check_strided(upper_span, StridedView{0, 8, 1});
        check_strided(upper_span, StridedView{1, 7, stride + 1});
    }
    munmap(mem3, page_bytes * 3);
}
}  // namespace adc014
