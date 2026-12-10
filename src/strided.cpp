#include "reduce.hpp"
#include <limits>
#include <stdexcept>
#include <vector>

namespace adc014 {
namespace {
// Returns the logical index of the first element whose backing position is
// outside the storage. Because stride is positive, legal positions form a
// prefix; the result equals view.length when every access is legal.
std::size_t find_first_illegal(std::size_t storage_size,
                               const StridedView& view) {
    std::size_t position = view.offset;
    for (std::size_t i = 0; i < view.length; ++i) {
        if (position >= storage_size) return i;
        // Keep the walk defined even for deliberately huge descriptors; an
        // overflowing next position can never be a legal array index.
        if (view.stride > std::numeric_limits<std::size_t>::max() - position)
            position = storage_size;
        else
            position += view.stride;
    }
    return view.length;
}

void validate_stride(const StridedView& view) {
    if (view.stride == 0)
        throw std::invalid_argument("strided view stride must be positive");
}

// Reduces exactly the validated legal prefix [0, legal_length). Every access
// is a single-float load at a position already known to belong to the
// storage, so the loop issues no bounds check and never reads a neighbouring
// column or crosses a guard page. Accumulation follows logical order into a
// double, keeping the result bit-identical to the element-wise reference.
double reduce_legal_prefix(std::span<const float> data,
                           const StridedView& view, std::size_t legal_length) {
    if (legal_length == 0) return 0.0;
    // A stride of one is a contiguous span: reuse the vectorized path, whose
    // tail uses per-lane loads and therefore cannot over-read at the boundary.
    if (view.stride == 1)
        return scalar_tail(data.subspan(view.offset, legal_length));
    double sum = 0.0;
    const float* position = data.data() + view.offset;
    const std::ptrdiff_t step = static_cast<std::ptrdiff_t>(view.stride);
    for (std::size_t i = 0; i < legal_length; ++i) {
        sum += *position;
        position += step;
    }
    return sum;
}
}  // namespace

StridedReduction reference_strided(std::span<const float> data,
                                   const StridedView& view) {
    validate_stride(view);
    double sum = 0.0;
    std::size_t position = view.offset;
    for (std::size_t i = 0; i < view.length; ++i) {
        // Bounds check always precedes the load, so the reference never
        // touches an illegal address even next to a guard page.
        if (position >= data.size()) return StridedReduction{sum, i};
        sum += data[position];
        if (view.stride > std::numeric_limits<std::size_t>::max() - position)
            position = data.size();
        else
            position += view.stride;
    }
    return StridedReduction{sum, view.length};
}

StridedReduction reduce_strided(std::span<const float> data,
                                const StridedView& view) {
    validate_stride(view);
    if (view.length == 0)
        return StridedReduction{0.0, 0};
    // Monotonicity of offset + i*stride: if the last element is in bounds,
    // every element is. This single test covers the common fully-legal view
    // and avoids any extra pass over the elements. A wrapping product can
    // never describe a legal position.
    const std::size_t steps = view.length - 1;
    const bool product_safe =
        steps == 0 || view.stride <=
                          std::numeric_limits<std::size_t>::max() / steps;
    const std::size_t last_step = steps * view.stride;
    if (product_safe && view.offset < data.size() &&
        last_step < data.size() - view.offset)
        return StridedReduction{
            reduce_legal_prefix(data, view, view.length), view.length};

    // Out-of-bounds descriptor: locate the first illegal logical element once,
    // then reduce only the legal prefix without further per-load checks.
    const std::size_t first_illegal = find_first_illegal(data.size(), view);
    return StridedReduction{
        reduce_legal_prefix(data, view, first_illegal), first_illegal};
}

StridedReduction reduce_strided_packed(std::span<const float> data,
                                       const StridedView& view) {
    validate_stride(view);
    const std::size_t first_illegal = find_first_illegal(data.size(), view);
    // The only extra residency is this single contiguous repacking copy.
    std::vector<float> packed;
    packed.resize(first_illegal);
    const float* position = data.data() + view.offset;
    const std::ptrdiff_t step = static_cast<std::ptrdiff_t>(view.stride);
    for (std::size_t i = 0; i < first_illegal; ++i) {
        packed[i] = *position;
        position += step;
    }
    return StridedReduction{segmented_tail(packed), first_illegal};
}

std::vector<StridedReduction> reduce_strided_many(
    std::span<const float> data, std::span<const StridedView> views) {
    std::vector<StridedReduction> output;
    output.reserve(views.size());
    // No mutable state is shared between views: each call only uses its
    // descriptor and the read-only backing array, so column views can be
    // interleaved freely.
    for (const StridedView& view : views)
        output.push_back(reduce_strided(data, view));
    return output;
}
}  // namespace adc014
