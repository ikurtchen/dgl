/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/coo2csr.cpp
 * @brief COO2CSR SYCL implementation
 */
#include <dgl/array.h>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;

namespace aten {
namespace sycl {

template <typename IdType>
void _SortedSearchKernelUpperBound(
    const IdType* hay, int64_t hay_size, const IdType* needles,
    int64_t num_needles, IdType* pos, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < num_needles) {
    const IdType ele = needles[tx];
    IdType lo = 0, hi = hay_size;
    while (lo < hi) {
      IdType mid = (lo + hi) >> 1;
      if (hay[mid] <= ele) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    pos[tx] = lo;
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
CSRMatrix COOToCSR(COOMatrix coo) {
  LOG(FATAL) << "Unreachable code.";
  return {};
}

template <>
CSRMatrix COOToCSR<kDGLSYCL, int32_t>(COOMatrix coo) {
  auto& queue = runtime::getCurrentSYCLQueue();
  bool row_sorted = coo.row_sorted;
  bool col_sorted = coo.col_sorted;
  if (!row_sorted) {
    coo = COOSort(coo, false);
    col_sorted = coo.col_sorted;
  }

  const int64_t nnz = coo.row->shape[0];
  if (!COOHasData(coo))
    coo.data = aten::Range(0, nnz, coo.row->dtype.bits, coo.row->ctx);

  IdArray rowids = Range(0, coo.num_rows, coo.row->dtype.bits, coo.row->ctx);
  const int nt = dgl::sycl::FindNumThreads(coo.num_rows);
  const int nb = (coo.num_rows + nt - 1) / nt;
  IdArray indptr = Full(0, coo.num_rows + 1, coo.row->dtype.bits, coo.row->ctx);
  SYCL_KERNEL_CALL(
      _SortedSearchKernelUpperBound, nb, nt, 0, queue, coo.row.Ptr<int32_t>(),
      nnz, rowids.Ptr<int32_t>(), coo.num_rows,
      indptr.Ptr<int32_t>() + 1, item);

  return CSRMatrix(
      coo.num_rows, coo.num_cols, indptr, coo.col, coo.data, col_sorted);
}

template <>
CSRMatrix COOToCSR<kDGLSYCL, int64_t>(COOMatrix coo) {
  const auto& ctx = coo.row->ctx;
  const auto nbits = coo.row->dtype.bits;
  auto& queue = runtime::getCurrentSYCLQueue();
  bool row_sorted = coo.row_sorted;
  bool col_sorted = coo.col_sorted;
  if (!row_sorted) {
    coo = COOSort(coo, false);
    col_sorted = coo.col_sorted;
  }

  const int64_t nnz = coo.row->shape[0];
  if (!COOHasData(coo))
    coo.data = aten::Range(0, nnz, coo.row->dtype.bits, coo.row->ctx);

  IdArray rowids = Range(0, coo.num_rows, nbits, ctx);
  const int nt = dgl::sycl::FindNumThreads(coo.num_rows);
  const int nb = (coo.num_rows + nt - 1) / nt;
  IdArray indptr = Full(0, coo.num_rows + 1, nbits, ctx);
  SYCL_KERNEL_CALL(
      _SortedSearchKernelUpperBound, nb, nt, 0, queue,
      coo.row.Ptr<int64_t>(), nnz, rowids.Ptr<int64_t>(), coo.num_rows,
      indptr.Ptr<int64_t>() + 1, item);

  return CSRMatrix(
      coo.num_rows, coo.num_cols, indptr, coo.col, coo.data, col_sorted);
}

template CSRMatrix COOToCSR<kDGLSYCL, int32_t>(COOMatrix coo);
template CSRMatrix COOToCSR<kDGLSYCL, int64_t>(COOMatrix coo);

}  // namespace sycl
}  // namespace aten
}  // namespace dgl