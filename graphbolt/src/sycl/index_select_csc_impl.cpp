/**
 *   Copyright (c) 2024 by Contributors
 * @file sycl/index_select_csc_impl.cpp
 * @brief Index select csc operator implementation on SYCL.
 */

#include <c10/core/ScalarType.h>

#include <cstdint>
#include <numeric>
#include <stdexcept>

namespace graphbolt {
namespace ops {

constexpr int GPU_CACHE_LINE_SIZE = 128;

template <typename indptr_t, typename indices_t, typename coo_rows_t>
void _CopyIndicesAlignedKernel(
    const indptr_t edge_count, const indptr_t* const indptr,
    const indptr_t* const output_indptr,
    const indptr_t* const output_indptr_aligned, const indices_t* const indices,
    const coo_rows_t* const coo_aligned_rows, indices_t* const output_indices,
    const int64_t* const perm, sycl::nd_item<1> item) {
  indptr_t idx = static_cast<indptr_t>(item.get_global_id(0));
  const int stride_x = item.get_global_range(0);

  while (idx < edge_count) {
    const auto permuted_row_pos = coo_aligned_rows[idx];
    const auto row_pos = perm ? perm[permuted_row_pos] : permuted_row_pos;
    const auto out_row = output_indptr[row_pos];
    const auto d = output_indptr[row_pos + 1] - out_row;
    const int offset = (reinterpret_cast<std::uintptr_t>(
                            indices + indptr[row_pos] -
                            output_indptr_aligned[permuted_row_pos]) %
                        GPU_CACHE_LINE_SIZE) /
                       sizeof(indices_t);
    const auto rofs = idx - output_indptr_aligned[permuted_row_pos] - offset;
    if (rofs >= 0 && rofs < d) {
      const auto in_idx = indptr[row_pos] + rofs;
      const auto u = indices[in_idx];
      output_indices[out_row + rofs] = u;
    }
    idx += stride_x;
  }
}

// Explicit template instantiations for common types
template void _CopyIndicesAlignedKernel<int32_t, uint8_t, int32_t>(
    const int32_t, const int32_t* const, const int32_t* const,
    const int32_t* const, const uint8_t* const, const int32_t* const,
    uint8_t* const, const int64_t* const, sycl::nd_item<1>);
template void _CopyIndicesAlignedKernel<int64_t, uint8_t, int32_t>(
    const int64_t, const int64_t* const, const int64_t* const,
    const int64_t* const, const uint8_t* const, const int32_t* const,
    uint8_t* const, const int64_t* const, sycl::nd_item<1>);
template void _CopyIndicesAlignedKernel<int32_t, uint32_t, int32_t>(
    const int32_t, const int32_t* const, const int32_t* const,
    const int32_t* const, const uint32_t* const, const int32_t* const,
    uint32_t* const, const int64_t* const, sycl::nd_item<1>);
template void _CopyIndicesAlignedKernel<int64_t, uint32_t, int32_t>(
    const int64_t, const int64_t* const, const int64_t* const,
    const int64_t* const, const uint32_t* const, const int32_t* const,
    uint32_t* const, const int64_t* const, sycl::nd_item<1>);
template void _CopyIndicesAlignedKernel<int32_t, uint64_t, int32_t>(
    const int32_t, const int32_t* const, const int32_t* const,
    const int32_t* const, const uint64_t* const, const int32_t* const,
    uint64_t* const, const int64_t* const, sycl::nd_item<1>);
template void _CopyIndicesAlignedKernel<int64_t, uint64_t, int32_t>(
    const int64_t, const int64_t* const, const int64_t* const,
    const int64_t* const, const uint64_t* const, const int32_t* const,
    uint64_t* const, const int64_t* const, sycl::nd_item<1>);

}  // namespace ops
}  // namespace graphbolt