/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/rowwise_sampling.cpp
 * @brief uniform rowwise sampling
 */

#include <dgl/random.h>
#include <dgl/runtime/device_api.h>
#include <dgl/runtime/tensordispatch.h>

#include <algorithm>
#include <numeric>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

using namespace dgl::sycl;
using namespace dgl::aten;
using TensorDispatcher = dgl::runtime::TensorDispatcher;

namespace dgl {
namespace aten {
namespace impl {

namespace {

constexpr int BLOCK_SIZE = 128;

template <typename IdType>
void _CSRRowWiseSampleDegreeKernel(
    const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    IdType* const out_deg, sycl::nd_item<1> item) {
  const int tIdx = item.get_local_id(0) + item.get_group(0) * item.get_local_range(0);

  if (tIdx < num_rows) {
    const int in_row = in_rows[tIdx];
    const int out_row = tIdx;
    out_deg[out_row] = sycl::min(
        static_cast<IdType>(num_picks), in_ptr[in_row + 1] - in_ptr[in_row]);

    if (out_row == num_rows - 1) {
      out_deg[num_rows] = 0;
    }
  }
}

template <typename IdType>
void _CSRRowWiseSampleDegreeReplaceKernel(
    const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    IdType* const out_deg, sycl::nd_item<1> item) {
  const int tIdx = item.get_local_id(0) + item.get_group(0) * item.get_local_range(0);

  if (tIdx < num_rows) {
    const int64_t in_row = in_rows[tIdx];
    const int64_t out_row = tIdx;

    if (in_ptr[in_row + 1] - in_ptr[in_row] == 0) {
      out_deg[out_row] = 0;
    } else {
      out_deg[out_row] = static_cast<IdType>(num_picks);
    }

    if (out_row == num_rows - 1) {
      out_deg[num_rows] = 0;
    }
  }
}

template <typename IdType, int TILE_SIZE>
void _CSRRowWiseSampleUniformKernel(
    const uint64_t rand_seed, const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    const IdType* const in_index, const IdType* const data,
    const IdType* const out_ptr, IdType* const out_rows, IdType* const out_cols,
    IdType* const out_idxs, sycl::nd_item<1> item) {
  int64_t out_row = item.get_group(0) * TILE_SIZE;
  const int64_t last_row =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE, num_rows);

  uint64_t pcg_state =
      rand_seed * item.get_group_range(0) + item.get_group(0) + item.get_local_id(0);

  while (out_row < last_row) {
    const int64_t row = in_rows[out_row];
    const int64_t in_row_start = in_ptr[row];
    const int64_t deg = in_ptr[row + 1] - in_row_start;
    const int64_t out_row_start = out_ptr[out_row];

    if (deg <= num_picks) {
      for (int idx = item.get_local_id(0); idx < deg; idx += BLOCK_SIZE) {
        const IdType in_idx = in_row_start + idx;
        out_rows[out_row_start + idx] = row;
        out_cols[out_row_start + idx] = in_index[in_idx];
        out_idxs[out_row_start + idx] = data ? data[in_idx] : in_idx;
      }
    } else {
      for (int idx = item.get_local_id(0); idx < num_picks; idx += BLOCK_SIZE) {
        out_idxs[out_row_start + idx] = idx;
      }
      item.barrier(sycl::access::fence_space::local_space);

      for (int idx = num_picks + item.get_local_id(0); idx < deg; idx += BLOCK_SIZE) {
        pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        const int num = rnd % (idx + 1);
        if (num < num_picks) {
          sycl::atomic_ref<IdType, sycl::memory_order::relaxed,
                           sycl::memory_scope::device,
                           sycl::access::address_space::global_space>
              ref(out_idxs[out_row_start + num]);
          IdType old_val = ref.load();
          while (old_val < idx &&
                 !ref.compare_exchange_strong(old_val, static_cast<IdType>(idx))) {
          }
        }
      }
      item.barrier(sycl::access::fence_space::local_space);

      for (int idx = item.get_local_id(0); idx < num_picks; idx += BLOCK_SIZE) {
        const IdType perm_idx = out_idxs[out_row_start + idx] + in_row_start;
        out_rows[out_row_start + idx] = row;
        out_cols[out_row_start + idx] = in_index[perm_idx];
        out_idxs[out_row_start + idx] = data ? data[perm_idx] : perm_idx;
      }
    }
    out_row += 1;
  }
}

template <typename IdType, int TILE_SIZE>
void _CSRRowWiseSampleUniformReplaceKernel(
    const uint64_t rand_seed, const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    const IdType* const in_index, const IdType* const data,
    const IdType* const out_ptr, IdType* const out_rows, IdType* const out_cols,
    IdType* const out_idxs, sycl::nd_item<1> item) {
  int64_t out_row = item.get_group(0) * TILE_SIZE;
  const int64_t last_row =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE, num_rows);

  uint64_t pcg_state =
      rand_seed * item.get_group_range(0) + item.get_group(0) + item.get_local_id(0);

  while (out_row < last_row) {
    const int64_t row = in_rows[out_row];
    const int64_t in_row_start = in_ptr[row];
    const int64_t out_row_start = out_ptr[out_row];
    const int64_t deg = in_ptr[row + 1] - in_row_start;

    if (deg > 0) {
      for (int idx = item.get_local_id(0); idx < num_picks; idx += BLOCK_SIZE) {
        pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        const int64_t edge = rnd % deg;
        const int64_t out_idx = out_row_start + idx;
        out_rows[out_idx] = row;
        out_cols[out_idx] = in_index[in_row_start + edge];
        out_idxs[out_idx] =
            data ? data[in_row_start + edge] : in_row_start + edge;
      }
    }
    out_row += 1;
  }
}

}  // namespace

///////////////////////////// CSR sampling //////////////////////////

template <DGLDeviceType XPU, typename IdType>
COOMatrix _CSRRowWiseSamplingUniform(
    CSRMatrix mat, IdArray rows, const int64_t num_picks, const bool replace) {
  const auto& ctx = rows->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();

  const int64_t num_rows = rows->shape[0];
  const IdType* const slice_rows = static_cast<const IdType*>(rows->data);

  IdArray picked_row =
      NewIdArray(num_rows * num_picks, ctx, sizeof(IdType) * 8);
  IdArray picked_col =
      NewIdArray(num_rows * num_picks, ctx, sizeof(IdType) * 8);
  IdArray picked_idx =
      NewIdArray(num_rows * num_picks, ctx, sizeof(IdType) * 8);
  IdType* const out_rows = static_cast<IdType*>(picked_row->data);
  IdType* const out_cols = static_cast<IdType*>(picked_col->data);
  IdType* const out_idxs = static_cast<IdType*>(picked_idx->data);

  const IdType* in_ptr = static_cast<IdType*>(mat.indptr->data);
  const IdType* in_cols = static_cast<IdType*>(mat.indices->data);
  const IdType* data = CSRHasData(mat)
                           ? static_cast<IdType*>(mat.data->data)
                           : nullptr;

  IdType* out_deg = static_cast<IdType*>(
      device->AllocWorkspace(ctx, (num_rows + 1) * sizeof(IdType)));
  if (replace) {
    int nt = 512;
    int nb = (num_rows + nt - 1) / nt;
    SYCL_KERNEL_CALL(
        (_CSRRowWiseSampleDegreeReplaceKernel<IdType>), nb, nt, 0, queue,
        num_picks, num_rows, slice_rows, in_ptr, out_deg, item);
  } else {
    int nt = 512;
    int nb = (num_rows + nt - 1) / nt;
    SYCL_KERNEL_CALL(
        (_CSRRowWiseSampleDegreeKernel<IdType>), nb, nt, 0, queue, num_picks,
        num_rows, slice_rows, in_ptr, out_deg, item);
  }

  IdType* out_ptr = static_cast<IdType*>(
      device->AllocWorkspace(ctx, (num_rows + 1) * sizeof(IdType)));

  IdType running_prefix = 0;
  std::vector<IdType> host_deg(num_rows + 1);
  device->CopyDataFromTo(
      out_deg, 0, host_deg.data(), 0, (num_rows + 1) * sizeof(IdType), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<IdType>::dtype);
  device->StreamSync(ctx, queue);

  for (int64_t i = 0; i < num_rows + 1; i++) {
    IdType val = host_deg[i];
    host_deg[i] = running_prefix;
    running_prefix += val;
  }
  host_deg[num_rows] = running_prefix;
  device->CopyDataFromTo(
      host_deg.data(), 0, out_ptr, 0, (num_rows + 1) * sizeof(IdType),
      DGLContext{kDGLCPU, 0}, ctx, DGLDataTypeTraits<IdType>::dtype);
  device->StreamSync(ctx, queue);
  device->FreeWorkspace(ctx, out_deg);

  const int64_t new_len = running_prefix;

  const uint64_t random_seed = RandomEngine::ThreadLocal()->RandInt(1000000000);

  constexpr int TILE_SIZE = 128 / BLOCK_SIZE;
  if (replace) {
    int nb = (num_rows + TILE_SIZE - 1) / TILE_SIZE;
    SYCL_KERNEL_CALL(
        (_CSRRowWiseSampleUniformReplaceKernel<IdType, TILE_SIZE>), nb, BLOCK_SIZE, 0,
        queue, random_seed, num_picks, num_rows, slice_rows, in_ptr,
        in_cols, data, out_ptr, out_rows, out_cols, out_idxs, item);
  } else {
    int nb = (num_rows + TILE_SIZE - 1) / TILE_SIZE;
    SYCL_KERNEL_CALL(
        (_CSRRowWiseSampleUniformKernel<IdType, TILE_SIZE>), nb, BLOCK_SIZE, 0,
        queue, random_seed, num_picks, num_rows, slice_rows, in_ptr, in_cols,
        data, out_ptr, out_rows, out_cols, out_idxs, item);
  }
  device->FreeWorkspace(ctx, out_ptr);

  picked_row = picked_row.CreateView({new_len}, picked_row->dtype);
  picked_col = picked_col.CreateView({new_len}, picked_col->dtype);
  picked_idx = picked_idx.CreateView({new_len}, picked_idx->dtype);

  return COOMatrix(
      mat.num_rows, mat.num_cols, picked_row, picked_col, picked_idx);
}

template <DGLDeviceType XPU, typename IdType>
COOMatrix CSRRowWiseSamplingUniform(
    CSRMatrix mat, IdArray rows, const int64_t num_picks, const bool replace) {
  if (num_picks == -1) {
    COOMatrix coo = CSRToCOO(CSRSliceRows(mat, rows), false);
    IdArray sliced_rows = IndexSelect(rows, coo.row);
    return COOMatrix(
        mat.num_rows, mat.num_cols, sliced_rows, coo.col, coo.data);
  } else {
    return _CSRRowWiseSamplingUniform<XPU, IdType>(
        mat, rows, num_picks, replace);
  }
}

template COOMatrix CSRRowWiseSamplingUniform<kDGLSYCL, int32_t>(
    CSRMatrix, IdArray, int64_t, bool);
template COOMatrix CSRRowWiseSamplingUniform<kDGLSYCL, int64_t>(
    CSRMatrix, IdArray, int64_t, bool);

}  // namespace impl
}  // namespace aten
}  // namespace dgl