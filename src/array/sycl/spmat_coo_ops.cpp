/**
 *  Copyright (c) 2024 by contributors.
 * @file array/sycl/spmat_coo_ops.cpp
 * @brief COO operator SYCL implementation
 */
#include <dgl/array.h>

#include <numeric>
#include <unordered_set>
#include <vector>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;
using namespace dgl::sycl;

namespace aten {
namespace sycl {

template <typename IdType>
void _COOGetRowNNZKernel(
    const IdType* row_indices, IdType* glb_cnt, const int64_t row_query,
    IdType nnz, sycl::local_accessor<IdType, 1> local_cnt,
    sycl::nd_item<1> item) {
  IdType tx = item.get_local_id(0);
  IdType bx = item.get_group(0);

  local_cnt[tx] = 0;
  item.barrier(sycl::access::fence_space::local_space);

  IdType start = bx * item.get_local_range(0);
  while (start < nnz) {
    if (start + tx < nnz)
      local_cnt[tx] =
          static_cast<IdType>(row_indices[start + tx] == row_query);
    item.barrier(sycl::access::fence_space::local_space);

    if (tx < 512) {
      local_cnt[tx] += local_cnt[tx + 512];
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tx < 256) {
      local_cnt[tx] += local_cnt[tx + 256];
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tx < 128) {
      local_cnt[tx] += local_cnt[tx + 128];
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tx < 64) {
      local_cnt[tx] += local_cnt[tx + 64];
    }
    item.barrier(sycl::access::fence_space::local_space);
    if (tx < 32) {
      IdType sum =
          sycl::reduce_over_group(item.get_sub_group(), local_cnt[tx],
                                  sycl::plus<IdType>());
      local_cnt[tx] = sum;
    }

    if (tx == 0) {
      sycl::atomic_ref<IdType, sycl::memory_order::relaxed,
                       sycl::memory_scope::device>
          aref(*glb_cnt);
      aref.fetch_add(local_cnt[0]);
    }
    start += item.get_local_range(0) * item.get_group_range(0);
  }
}

template <DGLDeviceType XPU, typename IdType>
int64_t COOGetRowNNZ(COOMatrix coo, int64_t row) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const auto& ctx = coo.row->ctx;
  IdType nnz = coo.row->shape[0];
  IdType nt = 1024;
  IdType nb = dgl::sycl::FindNumBlocks(
      (nnz + nt - 1) / nt, 0x7FFFFFFF);
  NDArray rst = NDArray::Empty({1}, coo.row->dtype, coo.row->ctx);
  _Fill(rst.Ptr<IdType>(), 1, IdType(0));

  if (nb > 0 && nt > 0) {
    queue.submit([&](sycl::handler& cgh) {
      sycl::local_accessor<IdType, 1> local_cnt(sycl::range<1>(1024), cgh);
      cgh.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(nb * nt), sycl::range<1>(nt)),
          [=](sycl::nd_item<1> item) {
            _COOGetRowNNZKernel<IdType>(
                coo.row.Ptr<IdType>(), rst.Ptr<IdType>(), row, nnz, local_cnt,
                item);
          });
    });
  }

  auto device = runtime::DeviceAPI::Get(ctx);
  IdType result = GetSYCLScalar<IdType>(device, ctx, rst.Ptr<IdType>());
  return result;
}

template int64_t COOGetRowNNZ<kDGLSYCL, int32_t>(COOMatrix, int64_t);
template int64_t COOGetRowNNZ<kDGLSYCL, int64_t>(COOMatrix, int64_t);

template <typename IdType>
void _COOGetAllRowNNZKernel(
    const IdType* row_indices, IdType* glb_cnts, IdType nnz,
    sycl::nd_item<1> item) {
  IdType eid =
      item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  while (eid < nnz) {
    IdType row = row_indices[eid];
    sycl::atomic_ref<IdType, sycl::memory_order::relaxed,
                     sycl::memory_scope::device>
        aref(glb_cnts[row]);
    aref.fetch_add(IdType(1));
    eid += item.get_local_range(0) * item.get_group_range(0);
  }
}

template <DGLDeviceType XPU, typename IdType>
NDArray COOGetRowNNZ(COOMatrix coo, NDArray rows) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const auto& ctx = coo.row->ctx;
  IdType nnz = coo.row->shape[0];
  IdType num_rows = coo.num_rows;
  IdType num_queries = rows->shape[0];
  if (num_queries == 1) {
    auto rows_cpu = rows.CopyTo(DGLContext{kDGLCPU, 0});
    int64_t row = *rows_cpu.Ptr<IdType>();
    IdType nt = 1024;
    IdType nb = dgl::sycl::FindNumBlocks(
        (nnz + nt - 1) / nt, 0x7FFFFFFF);
    NDArray rst = NDArray::Empty({1}, coo.row->dtype, coo.row->ctx);
    _Fill(rst.Ptr<IdType>(), 1, IdType(0));

    if (nb > 0 && nt > 0) {
      queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<IdType, 1> local_cnt(sycl::range<1>(1024), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nb * nt), sycl::range<1>(nt)),
            [=](sycl::nd_item<1> item) {
              _COOGetRowNNZKernel<IdType>(
                  coo.row.Ptr<IdType>(), rst.Ptr<IdType>(), row, nnz,
                  local_cnt, item);
            });
      });
    }
    return rst;
  } else {
    IdType nt = 1024;
    IdType nb = dgl::sycl::FindNumBlocks(
        (nnz + nt - 1) / nt, 0x7FFFFFFF);
    NDArray in_degrees = NDArray::Empty({num_rows}, rows->dtype, rows->ctx);
    _Fill(in_degrees.Ptr<IdType>(), num_rows, IdType(0));
    SYCL_KERNEL_CALL(
        (_COOGetAllRowNNZKernel<IdType>), nb, nt, 0, queue,
        coo.row.Ptr<IdType>(), in_degrees.Ptr<IdType>(), nnz, item);
    return IndexSelect(in_degrees, rows);
  }
}

template NDArray COOGetRowNNZ<kDGLSYCL, int32_t>(COOMatrix, NDArray);
template NDArray COOGetRowNNZ<kDGLSYCL, int64_t>(COOMatrix, NDArray);

}  // namespace sycl
}  // namespace aten
}  // namespace dgl