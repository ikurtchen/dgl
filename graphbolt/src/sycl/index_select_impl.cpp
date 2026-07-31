/**
 *   Copyright (c) 2024 by Contributors
 * @file sycl/index_select_impl.cpp
 * @brief Index select operator implementation on SYCL.
 */

#include <c10/core/ScalarType.h>

#include <numeric>
#include <stdexcept>

// Note: graphbolt includes its own CUDA-style kernels. For SYCL, we reference
// the common utilities from the graphbolt namespace path.

namespace graphbolt {
namespace ops {

constexpr int GPU_CACHE_LINE_SIZE = 128;

template <typename DType, typename IdType>
void IndexSelectSingleKernel(
    const DType* input, const int64_t input_len, const IdType* index,
    const int64_t output_len, DType* output,
    const int64_t* permutation, sycl::nd_item<1> item) {
  int64_t out_row_index = item.get_global_id(0);
  int stride = item.get_global_range(0);
  while (out_row_index < output_len) {
    const auto out_row =
        permutation ? permutation[out_row_index] : out_row_index;
    output[out_row] = input[index[out_row_index]];
    out_row_index += stride;
  }
}

template <typename DType, typename IdType>
void IndexSelectMultiKernel(
    const DType* const input, const int64_t input_len,
    const int64_t feature_size, const IdType* const index,
    const int64_t output_len, DType* const output,
    const int64_t* permutation, sycl::nd_item<2> item) {
  int64_t out_row_index =
      item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);

  const int64_t stride = item.get_local_range(1) * item.get_group_range(0);

  while (out_row_index < output_len) {
    int64_t column = item.get_local_id(0);
    const int64_t in_row = index[out_row_index];
    const auto out_row =
        permutation ? permutation[out_row_index] : out_row_index;
    while (column < feature_size) {
      output[out_row * feature_size + column] =
          input[in_row * feature_size + column];
      column += item.get_local_range(0);
    }
    out_row_index += stride;
  }
}

template <typename DType, typename IdType>
void IndexSelectMultiKernelAligned(
    const DType* const input, const int64_t input_len,
    const int64_t feature_size, const IdType* const index,
    const int64_t output_len, DType* const output,
    const int64_t* permutation, sycl::nd_item<2> item) {
  int64_t out_row_index =
      item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);

  const int64_t stride = item.get_local_range(1) * item.get_group_range(0);

  while (out_row_index < output_len) {
    int64_t col = item.get_local_id(0);
    const int64_t in_row = index[out_row_index];
    const int64_t idx_offset =
        ((uint64_t)(&input[in_row * feature_size]) % GPU_CACHE_LINE_SIZE) /
        sizeof(DType);
    col = col - idx_offset;
    const auto out_row =
        permutation ? permutation[out_row_index] : out_row_index;
    while (col < feature_size) {
      if (col >= 0)
        output[out_row * feature_size + col] =
            input[in_row * feature_size + col];
      col += item.get_local_range(0);
    }
    out_row_index += stride;
  }
}

}  // namespace ops
}  // namespace graphbolt