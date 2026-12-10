#pragma once
#include <cstddef>
#include <span>
#include <vector>

namespace adc014 {
struct ParallelResult {
    double sum;
    std::vector<std::size_t> completion_order;
};
struct ViewTask { std::size_t begin; std::size_t length; };
// Logical view data[offset + i * stride], i in [0, length).
struct StridedView {
    std::size_t offset;
    std::size_t length;
    std::size_t stride;
};
struct StridedReduction {
    double sum;
    // Logical index of the first element whose backing position is outside
    // the storage; equals length when every view element is legal.
    std::size_t first_illegal;
};
using Reducer = double (*)(std::span<const float>);
std::vector<float> workload(std::size_t count);
double reference(std::span<const float> data);
double scalar_tail(std::span<const float> data);
double masked_tail(std::span<const float> data);
double segmented_tail(std::span<const float> data);
double vector_prefix(std::span<const float> data, std::size_t& consumed);
void guard_check();
ParallelResult parallel_unordered(std::span<const float> data,
                                  std::span<const std::size_t> ends);
// Deterministic timing fixture for the numerical-order regression test.
ParallelResult parallel_test_schedule(std::span<const float> data,
                                      std::span<const std::size_t> ends,
                                      std::span<const int> pause_us);
std::vector<double> window_reference(std::span<const float> data,
                                     std::size_t width, std::size_t stride);
std::vector<double> reduce_many(std::span<const float> data,
                                std::span<const ViewTask> views);
// Element-wise reference: checks bounds before every load and reports the
// first illegal logical position.
StridedReduction reference_strided(std::span<const float> data,
                                   const StridedView& view);
// Vectorized/checked strided reduction: legal elements are reached with
// single-float loads (contiguous SIMD only for stride 1), never reading
// outside validated positions. Result is bit-identical to the reference and
// requires no extra heap residency.
StridedReduction reduce_strided(std::span<const float> data,
                                const StridedView& view);
// Comparison path whose only extra residency is one contiguous repacking copy.
StridedReduction reduce_strided_packed(std::span<const float> data,
                                       const StridedView& view);
std::vector<StridedReduction> reduce_strided_many(
    std::span<const float> data, std::span<const StridedView> views);
// Guard-page fixture for strided views (linked only into the test binary).
void strided_guard_check();
}
