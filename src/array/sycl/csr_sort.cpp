/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/csr_sort.cpp
 * @brief Sort CSR index - SYCL implementation
 */
#include <dgl/array.h>

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;

namespace aten {
namespace sycl {

template <typename IdType>
void _SegmentIsSorted(
    const IdType* indptr, const IdType* indices, int64_t num_rows,
    int8_t* flags, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < num_rows) {
    bool f = true;
    for (IdType i = indptr[tx] + 1; f && i < indptr[tx + 1]; ++i) {
      f = (indices[i - 1] <= indices[i]);
    }
    flags[tx] = static_cast<int8_t>(f);
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
bool CSRIsSorted(CSRMatrix csr) {
  const auto& ctx = csr.indptr->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();
  auto device = runtime::DeviceAPI::Get(ctx);
  int8_t* flags =
      static_cast<int8_t*>(device->AllocWorkspace(ctx, csr.num_rows));
  const int nt = dgl::sycl::FindNumThreads(csr.num_rows);
  const int nb = (csr.num_rows + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      _SegmentIsSorted, nb, nt, 0, queue, csr.indptr.Ptr<IdType>(),
      csr.indices.Ptr<IdType>(), csr.num_rows, flags, item);

  auto policy = oneapi::dpl::execution::make_device_policy(queue);
  bool ret = oneapi::dpl::all_of(
      policy, flags, flags + csr.num_rows,
      [](int8_t v) { return v != 0; });
  device->FreeWorkspace(ctx, flags);
  return ret;
}

template bool CSRIsSorted<kDGLSYCL, int32_t>(CSRMatrix csr);
template bool CSRIsSorted<kDGLSYCL, int64_t>(CSRMatrix csr);

template <DGLDeviceType XPU, typename IdType>
void CSRSort_(CSRMatrix* csr) {
  LOG(FATAL) << "Unreachable codes";
}

template <>
void CSRSort_<kDGLSYCL, int32_t>(CSRMatrix* csr) {
  auto& queue = runtime::getCurrentSYCLQueue();

  const auto& ctx = csr->indptr->ctx;
  const int64_t nnz = csr->indices->shape[0];
  if (!aten::CSRHasData(*csr))
    csr->data = aten::Range(0, nnz, csr->indices->dtype.bits, ctx);

  auto policy = oneapi::dpl::execution::make_device_policy(queue);

  const int32_t nrows = csr->num_rows;
  const int32_t* offsets = csr->indptr.Ptr<int32_t>();

  IdArray new_indices = csr->indices.Clone();
  IdArray new_data = csr->data.Clone();
  int32_t* key = new_indices.Ptr<int32_t>();
  int32_t* val = new_data.Ptr<int32_t>();

  for (int32_t row = 0; row < nrows; ++row) {
    int32_t seg_offset = offsets[row];
    int32_t seg_len = offsets[row + 1] - seg_offset;
    if (seg_len > 1) {
      oneapi::dpl::sort_by_key(
          policy, key + seg_offset, key + offsets[row + 1],
          val + seg_offset,
          [](int32_t a, int32_t b) { return a < b; });
    }
  }

  csr->sorted = true;
  csr->indices = new_indices;
  csr->data = new_data;
}

template <>
void CSRSort_<kDGLSYCL, int64_t>(CSRMatrix* csr) {
  auto& queue = runtime::getCurrentSYCLQueue();

  const auto& ctx = csr->indptr->ctx;
  const int64_t nnz = csr->indices->shape[0];
  const auto nbits = csr->indptr->dtype.bits;
  if (!aten::CSRHasData(*csr)) csr->data = aten::Range(0, nnz, nbits, ctx);

  auto policy = oneapi::dpl::execution::make_device_policy(queue);

  const int64_t nrows = csr->num_rows;
  const int64_t* offsets = csr->indptr.Ptr<int64_t>();

  IdArray new_indices = csr->indices.Clone();
  IdArray new_data = csr->data.Clone();
  int64_t* key = new_indices.Ptr<int64_t>();
  int64_t* val = new_data.Ptr<int64_t>();

  for (int64_t row = 0; row < nrows; ++row) {
    int64_t seg_offset = offsets[row];
    int64_t seg_len = offsets[row + 1] - seg_offset;
    if (seg_len > 1) {
      oneapi::dpl::sort_by_key(
          policy, key + seg_offset, key + offsets[row + 1],
          val + seg_offset,
          [](int64_t a, int64_t b) { return a < b; });
    }
  }

  csr->sorted = true;
  csr->indices = new_indices;
  csr->data = new_data;
}

template void CSRSort_<kDGLSYCL, int32_t>(CSRMatrix* csr);
template void CSRSort_<kDGLSYCL, int64_t>(CSRMatrix* csr);

}  // namespace sycl
}  // namespace aten
}  // namespace dgl