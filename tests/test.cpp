#include "reduce.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    for (std::size_t count = 0; count <= 257; ++count) {
        auto values = adc014::workload(count + 3);
        for (std::size_t offset = 0; offset < 4; ++offset) {
            const std::span<const float> input(values.data() + offset, count);
            const double expected = adc014::reference(input);
            const double tolerance = 1e-4 + 1e-5 * std::abs(expected);
            for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
                assert(std::abs(reducer(input) - expected) <= tolerance);
        }
    }
    adc014::guard_check();
    std::vector<float> overflow(12, 0);
    overflow[0] = 2e38f; overflow[4] = 2e38f; overflow[8] = -2e38f;
    std::vector<float> cancellation(12, 0);
    cancellation[0] = 1e8f; cancellation[4] = 1; cancellation[8] = -1e8f;
    for (const auto& values : {overflow, cancellation}) {
        const double expected = adc014::reference(values);
        for (auto reducer : {adc014::scalar_tail, adc014::masked_tail, adc014::segmented_tail})
            assert(std::abs(reducer(values) - expected) <= 1e-4 + 1e-5 * std::abs(expected));
    }
    const std::vector<float> unstable{2e38f, -2e38f, 1.0f};
    const std::vector<std::size_t> ends{1, 2, 3};
    const std::vector<int> ordered_delays{0, 50000, 100000};
    const std::vector<int> reordered_delays{0, 100000, 50000};
    const auto ordered = adc014::parallel_test_schedule(unstable, ends, ordered_delays);
    const auto reordered = adc014::parallel_test_schedule(unstable, ends, reordered_delays);
    assert((ordered.completion_order == std::vector<std::size_t>{0, 1, 2}));
    assert((reordered.completion_order == std::vector<std::size_t>{0, 2, 1}));
    assert(ordered.sum == 1.0 && reordered.sum == 0.0);
    const auto windows = adc014::window_reference(unstable, 2, 1);
    assert(windows.size() == 3);
    assert(windows[0] == adc014::reference(std::span<const float>(unstable).subspan(0, 2)));
    assert(windows[1] == adc014::reference(std::span<const float>(unstable).subspan(1, 2)));
    assert(windows[2] == 1.0);
    const std::vector<adc014::ViewTask> views{{0, 2}, {1, 2}, {3, 0}};
    const auto batch_values = adc014::reduce_many(unstable, views);
    assert(batch_values.size() == 3);
    assert(batch_values[0] == windows[0] && batch_values[1] == windows[1]);
    assert(batch_values[2] == 0.0);
    bool rejected = false;
    try { adc014::parallel_test_schedule(unstable, std::vector<std::size_t>{2, 2},
                                     std::vector<int>{0, 0}); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);

    // Strided views: the vectorized path must match the element-wise
    // reference exactly, including the first illegal position.
    for (std::size_t count = 0; count <= 200; ++count) {
        auto values = adc014::workload(count + 5);
        const std::span<const float> storage(values);
        const std::size_t strides[] = {1u, 2u, 3u, 4u, 7u};
        for (std::size_t stride : strides) {
            for (std::size_t offset = 0; offset <= 4 && offset <= count + 1; ++offset) {
                const std::size_t legal_length =
                    offset >= count ? 0 : (count - 1 - offset) / stride + 1;
                const std::size_t lengths[] = {0u, 1u, legal_length,
                                                legal_length + 1, legal_length + 5};
                for (std::size_t length : lengths) {
                    const adc014::StridedView view{offset, length, stride};
                    const auto ref = adc014::reference_strided(storage, view);
                    const auto fast = adc014::reduce_strided(storage, view);
                    const auto packed = adc014::reduce_strided_packed(storage, view);
                    assert(fast.first_illegal == ref.first_illegal);
                    assert(fast.sum == ref.sum);
                    assert(packed.first_illegal == ref.first_illegal);
                    assert(std::abs(packed.sum - ref.sum) <=
                           1e-4 + 1e-5 * std::abs(ref.sum));
                }
            }
        }
    }
    // Row-major matrix columns: several views share one backing array and are
    // consumed interleaved, with the stride changed between repeated calls.
    {
        constexpr std::size_t width = 11;
        constexpr std::size_t height = 17;
        auto matrix = adc014::workload(width * height);
        const std::span<const float> storage(matrix);
        std::vector<adc014::StridedReduction> baseline(width);
        for (std::size_t column = 0; column < width; ++column) {
            const adc014::StridedView view{column, height, width};
            baseline[column] = adc014::reference_strided(storage, view);
        }
        std::vector<adc014::StridedView> order;
        for (std::size_t round = 0; round < 3; ++round)
            for (std::size_t column = 0; column < width; ++column)
                order.push_back(adc014::StridedView{column, height, width});
        const auto interleaved = adc014::reduce_strided_many(storage, order);
        assert(interleaved.size() == order.size());
        for (std::size_t call = 0; call < order.size(); ++call) {
            const auto& expect = baseline[order[call].offset];
            assert(interleaved[call].first_illegal == expect.first_illegal);
            assert(interleaved[call].sum == expect.sum);
        }
        // Re-measure the same column under several strides after the batch;
        // no earlier view state may leak into these results.
        for (std::size_t stride : {1u, 2u, 3u, 5u, 11u}) {
            const adc014::StridedView view{1, height, stride};
            const auto ref = adc014::reference_strided(storage, view);
            const auto fast = adc014::reduce_strided(storage, view);
            assert(fast.first_illegal == ref.first_illegal);
            assert(fast.sum == ref.sum);
        }
        // Empty columns never touch storage and are always fully legal.
        for (std::size_t offset = 0; offset <= matrix.size(); ++offset) {
            const adc014::StridedView empty{offset, 0, 3};
            const auto ref = adc014::reference_strided(storage, empty);
            const auto fast = adc014::reduce_strided(storage, empty);
            assert(ref.first_illegal == 0 && fast.first_illegal == 0);
            assert(ref.sum == 0.0 && fast.sum == 0.0);
        }
    }
    // Zero stride cannot describe a well-formed view.
    {
        const auto values = adc014::workload(8);
        bool bad_stride = false;
        try { adc014::reduce_strided(values, adc014::StridedView{0, 4, 0}); }
        catch (const std::invalid_argument&) { bad_stride = true; }
        assert(bad_stride);
        bad_stride = false;
        try { adc014::reference_strided(values, adc014::StridedView{0, 4, 0}); }
        catch (const std::invalid_argument&) { bad_stride = true; }
        assert(bad_stride);
        bad_stride = false;
        try { adc014::reduce_strided_packed(values,
                                            adc014::StridedView{0, 4, 0}); }
        catch (const std::invalid_argument&) { bad_stride = true; }
        assert(bad_stride);
    }
    // Pin the first-illegal semantics independently of the reference output.
    {
        const auto values = adc014::workload(10);
        const std::span<const float> storage(values);
        // i in [0,3] legal (positions 0,2,4,6), i=4 would reach position 8...
        assert(adc014::reduce_strided(storage, {0, 5, 2}).first_illegal == 5);
        // ...and one more element reaches position 10, outside 10 elements.
        const auto over = adc014::reduce_strided(storage, {0, 6, 2});
        assert(over.first_illegal == 5);
        // Offset itself outside the storage: element 0 is the first illegal.
        assert(adc014::reduce_strided(storage, {10, 3, 1}).first_illegal == 0);
        assert(adc014::reference_strided(storage, {10, 3, 1}).first_illegal == 0);
        // A fully legal view reports length, meaning "no illegal element".
        const auto legal = adc014::reduce_strided(storage, {1, 4, 2});
        assert(legal.first_illegal == 4);
        assert(legal.sum == adc014::reference_strided(storage, {1, 4, 2}).sum);
        // The illegal-element path must produce the prefix sum only.
        const auto prefix = adc014::reference_strided(storage, {0, 6, 2});
        assert(over.sum == prefix.sum);
        // Huge descriptor whose (length-1)*stride would wrap size_t: it must
        // be treated as illegal rather than accidentally looking in bounds.
        constexpr std::size_t huge = std::size_t(-1);
        const auto wrapped = adc014::reduce_strided(storage, {0, huge, huge});
        const auto wrapped_ref =
            adc014::reference_strided(storage, {0, huge, huge});
        assert(wrapped.first_illegal == wrapped_ref.first_illegal);
        assert(wrapped.sum == wrapped_ref.sum);
    }
    adc014::strided_guard_check();
    std::cout << "length/alignment matrix and guard-page checks passed\n";
}
