/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/uvm_index_select.cpp
 * @brief UVM index select SYCL kernel implementation
 */

#include <dgl/array.h>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

#define CACHE_LINE_SIZE 128

namespace dgl {
namespace aten {
namespace impl {

template <typename DType, typename IdType>
void IndexSelectMultiKernelAligned(
    const DType* const array, const int64_t num_feat, const IdType* const index,
    const int64_t length, const int64_t arr_len, DType* const out,
    const int64_t* perm, sycl::nd_item<2> item) {
  int64_t out_row_index =
      item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);

  const int64_t stride = item.get_local_range(1) * item.get_group_range(0);

  while (out_row_index < length) {
    int64_t col = item.get_local_id(0);
    const int64_t in_row = index[out_row_index];
    const int64_t idx_offset =
        ((uint64_t)(&array[in_row * num_feat]) % CACHE_LINE_SIZE) /
        sizeof(DType);
    col = col - idx_offset;
    const auto out_row = perm ? perm[out_row_index] : out_row_index;
    while (col < num_feat) {
      if (col >= 0)
        out[out_row * num_feat + col] = array[in_row * num_feat + col];
      col += item.get_local_range(0);
    }
    out_row_index += stride;
  }
}

}  // namespace impl
}  // namespace aten
}  // namespace dgl