/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/coo_sort.cpp
 * @brief Sort COO index - SYCL implementation
 */
#include <dgl/array.h>

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>

#include "../../c_api_common.h"
#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;

namespace aten {
namespace sycl {

template <typename IdType>
void _COOEncodeEdgesKernel(
    const IdType* const row, const IdType* const col, const int64_t nnz,
    const int col_bits, IdType* const key, sycl::nd_item<1> item) {
  int64_t tx = static_cast<int64_t>(item.get_global_id(0));

  if (tx < nnz) {
    key[tx] = row[tx] << col_bits | col[tx];
  }
}

template <typename IdType>
void _COODecodeEdgesKernel(
    const IdType* const key, const int64_t nnz, const int col_bits,
    IdType* const row, IdType* const col, sycl::nd_item<1> item) {
  int64_t tx = static_cast<int64_t>(item.get_global_id(0));

  if (tx < nnz) {
    const IdType k = key[tx];
    row[tx] = k >> col_bits;
    col[tx] = k & ((1 << col_bits) - 1);
  }
}

template <DGLDeviceType XPU, typename IdType>
void COOSort_(COOMatrix* coo, bool sort_column) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const int row_bits = dgl::sycl::_NumberOfBits(coo->num_rows);

  const int64_t nnz = coo->row->shape[0];
  if (sort_column) {
    const int col_bits = dgl::sycl::_NumberOfBits(coo->num_cols);
    const int num_bits = row_bits + col_bits;

    const int nt = 256;
    const int nb = (nnz + nt - 1) / nt;
    CHECK(static_cast<int64_t>(nb) * nt >= nnz);

    IdArray pos = aten::NewIdArray(nnz, coo->row->ctx, coo->row->dtype.bits);

    SYCL_KERNEL_CALL(
        _COOEncodeEdgesKernel, nb, nt, 0, queue, coo->row.Ptr<IdType>(),
        coo->col.Ptr<IdType>(), nnz, col_bits, pos.Ptr<IdType>(), item);

    auto sorted = Sort(pos, num_bits);

    SYCL_KERNEL_CALL(
        _COODecodeEdgesKernel, nb, nt, 0, queue,
        sorted.first.Ptr<IdType>(), nnz, col_bits, coo->row.Ptr<IdType>(),
        coo->col.Ptr<IdType>(), item);

    if (aten::COOHasData(*coo))
      coo->data = IndexSelect(coo->data, sorted.second);
    else
      coo->data = AsNumBits(sorted.second, coo->row->dtype.bits);
    coo->row_sorted = coo->col_sorted = true;
  } else {
    const int num_bits = row_bits;

    auto sorted = Sort(coo->row, num_bits);

    coo->row = sorted.first;
    coo->col = IndexSelect(coo->col, sorted.second);

    if (aten::COOHasData(*coo))
      coo->data = IndexSelect(coo->data, sorted.second);
    else
      coo->data = AsNumBits(sorted.second, coo->row->dtype.bits);
    coo->row_sorted = true;
  }
}

template void COOSort_<kDGLSYCL, int32_t>(COOMatrix* coo, bool sort_column);
template void COOSort_<kDGLSYCL, int64_t>(COOMatrix* coo, bool sort_column);

template <typename IdType>
void _COOIsSortedKernel(
    const IdType* row, const IdType* col, int64_t nnz, int8_t* row_sorted,
    int8_t* col_sorted, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < nnz) {
    if (tx == 0) {
      row_sorted[0] = 1;
      col_sorted[0] = 1;
    } else {
      row_sorted[tx] = static_cast<int8_t>(row[tx - 1] <= row[tx]);
      col_sorted[tx] =
          static_cast<int8_t>(row[tx - 1] < row[tx] || col[tx - 1] <= col[tx]);
    }
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
std::pair<bool, bool> COOIsSorted(COOMatrix coo) {
  const int64_t nnz = coo.row->shape[0];
  const auto& ctx = coo.row->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();
  auto device = runtime::DeviceAPI::Get(ctx);
  int8_t* row_flags = static_cast<int8_t*>(device->AllocWorkspace(ctx, nnz));
  int8_t* col_flags = static_cast<int8_t*>(device->AllocWorkspace(ctx, nnz));
  const int nt = dgl::sycl::FindNumThreads(nnz);
  const int nb = (nnz + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      _COOIsSortedKernel, nb, nt, 0, queue, coo.row.Ptr<IdType>(),
      coo.col.Ptr<IdType>(), nnz, row_flags, col_flags, item);

  auto policy = oneapi::dpl::execution::make_device_policy(queue);
  const bool row_sorted = oneapi::dpl::all_of(
      policy, row_flags, row_flags + nnz,
      [](int8_t v) { return v != 0; });
  const bool col_sorted =
      row_sorted ? oneapi::dpl::all_of(
          policy, col_flags, col_flags + nnz,
          [](int8_t v) { return v != 0; })
                 : false;

  device->FreeWorkspace(ctx, row_flags);
  device->FreeWorkspace(ctx, col_flags);

  return {row_sorted, col_sorted};
}

template std::pair<bool, bool> COOIsSorted<kDGLSYCL, int32_t>(COOMatrix coo);
template std::pair<bool, bool> COOIsSorted<kDGLSYCL, int64_t>(COOMatrix coo);

}  // namespace sycl
}  // namespace aten
}  // namespace dgl