/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/rowwise_sampling_prob.cpp
 * @brief weighted rowwise sampling for SYCL.
 *        Migrated from array/cuda/rowwise_sampling_prob.cu.
 *        Uses PCG RNG inline and local-memory exclusive scan
 *        in place of cub::BlockScan.
 */
#include <dgl/random.h>
#include <dgl/runtime/device_api.h>

#include <algorithm>
#include <cmath>
#include <numeric>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {
namespace aten {
namespace impl {

namespace {

constexpr int BLOCK_SIZE = 128;

// ----------- helper: DoubleSlice -----------

template <typename IdType, typename FloatType>
inline void _DoubleSlice(
    const FloatType* const array, const IdType* const idx_data,
    const IdType idx, const IdType offset, FloatType* const out) {
  if (idx_data) {
    *out = array[idx_data[offset + idx]];
  } else {
    *out = array[offset + idx];
  }
}

// ----------- kernel 1: _CSRRowWiseSampleDegreeKernel -----------

template <typename IdType>
void _CSRRowWiseSampleDegreeKernel(
    const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    IdType* const out_deg, IdType* const temp_deg,
    sycl::nd_item<1> item) {
  const int64_t tIdx =
      item.get_local_id(0) + item.get_group(0) * item.get_local_range(0);

  if (tIdx < num_rows) {
    const int64_t in_row = in_rows[tIdx];
    const int64_t out_row = tIdx;
    const IdType deg = in_ptr[in_row + 1] - in_ptr[in_row];
    temp_deg[out_row] = deg > static_cast<IdType>(num_picks) ? deg : 0;
    out_deg[out_row] = sycl::min(static_cast<IdType>(num_picks), deg);

    if (out_row == num_rows - 1) {
      out_deg[num_rows] = 0;
      temp_deg[num_rows] = 0;
    }
  }
}

// ----------- kernel 2: _CSRRowWiseSampleDegreeReplaceKernel -----------

template <typename IdType>
void _CSRRowWiseSampleDegreeReplaceKernel(
    const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    IdType* const out_deg, IdType* const temp_deg,
    sycl::nd_item<1> item) {
  const int64_t tIdx =
      item.get_local_id(0) + item.get_group(0) * item.get_local_range(0);

  if (tIdx < num_rows) {
    const int64_t in_row = in_rows[tIdx];
    const int64_t out_row = tIdx;
    const IdType deg = in_ptr[in_row + 1] - in_ptr[in_row];
    temp_deg[out_row] = deg;
    out_deg[out_row] = deg == 0 ? 0 : static_cast<IdType>(num_picks);

    if (out_row == num_rows - 1) {
      out_deg[num_rows] = 0;
      temp_deg[num_rows] = 0;
    }
  }
}

// ----------- kernel 3: _CSRAResValueKernel -----------

template <typename IdType, typename FloatType, int TILE_SIZE>
void _CSRAResValueKernel(
    const uint64_t rand_seed, const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    const IdType* const data, const FloatType* const prob,
    const IdType* const ares_ptr, IdType* const ares_idxs,
    FloatType* const ares, sycl::nd_item<1> item) {
  int64_t out_row = item.get_group(0) * TILE_SIZE;
  const int64_t last_row =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE,
                num_rows);

  // PCG random state initialized per block + thread
  uint64_t pcg_state =
      rand_seed * item.get_group_range(0) + item.get_group(0) +
      item.get_local_id(0);

  while (out_row < last_row) {
    const int64_t row = in_rows[out_row];
    const int64_t in_row_start = in_ptr[row];
    const int64_t deg = in_ptr[row + 1] - in_row_start;
    if (deg > num_picks) {
      const int64_t ares_row_start = ares_ptr[out_row];

      for (int64_t idx = item.get_local_id(0); idx < deg;
           idx += BLOCK_SIZE) {
        const int64_t in_idx = in_row_start + idx;
        const int64_t ares_idx = ares_row_start + idx;
        FloatType item_prob;
        _DoubleSlice<IdType, FloatType>(
            prob, data, idx, in_row_start, &item_prob);

        // PCG uniform random float in [0,1)
        pcg_state =
            pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd =
            (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        float uniform =
            static_cast<float>(rnd) / static_cast<float>(0xFFFFFFFFu);

        // A-Res = pow(uniform, 1/prob)
        ares[ares_idx] = static_cast<FloatType>(
            sycl::pow(uniform, 1.0f / item_prob));
        ares_idxs[ares_idx] = static_cast<IdType>(in_idx);
      }
    }
    out_row += 1;
  }
}

// ----------- kernel 4: _CSRRowWiseSampleKernel -----------

template <typename IdType, typename FloatType, int TILE_SIZE>
void _CSRRowWiseSampleKernel(
    const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    const IdType* const in_cols, const IdType* const data,
    const IdType* const out_ptr, const IdType* const ares_ptr,
    const IdType* const sort_ares_idxs, IdType* const out_rows,
    IdType* const out_cols, IdType* const out_idxs,
    sycl::nd_item<1> item) {
  int64_t out_row = item.get_group(0) * TILE_SIZE;
  const int64_t last_row =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE,
                num_rows);

  while (out_row < last_row) {
    const int64_t row = in_rows[out_row];
    const int64_t in_row_start = in_ptr[row];
    const int64_t out_row_start = out_ptr[out_row];
    const int64_t deg = in_ptr[row + 1] - in_row_start;

    if (deg > num_picks) {
      const int64_t ares_row_start = ares_ptr[out_row];
      for (int64_t idx = item.get_local_id(0); idx < num_picks;
           idx += BLOCK_SIZE) {
        const int64_t out_idx = out_row_start + idx;
        const int64_t ares_idx = ares_row_start + idx;
        const int64_t in_idx = sort_ares_idxs[ares_idx];
        out_rows[out_idx] = static_cast<IdType>(row);
        out_cols[out_idx] = in_cols[in_idx];
        out_idxs[out_idx] =
            static_cast<IdType>(data ? data[in_idx] : in_idx);
      }
    } else {
      for (int64_t idx = item.get_local_id(0); idx < deg;
           idx += BLOCK_SIZE) {
        const int64_t out_idx = out_row_start + idx;
        const int64_t in_idx = in_row_start + idx;
        out_rows[out_idx] = static_cast<IdType>(row);
        out_cols[out_idx] = in_cols[in_idx];
        out_idxs[out_idx] =
            static_cast<IdType>(data ? data[in_idx] : in_idx);
      }
    }
    out_row += 1;
  }
}

// ----------- exclusive scan in work-group local memory -----------
// Replaces cub::BlockScan for CDF prefix-sum computation.

/**
 * @brief Work-group exclusive scan (Blelloch-style up-sweep / down-sweep)
 *        using local memory.  For a full description see the algorithm in
 *        sycl-reference → sycl-kernel-patterns.md
 *
 * @param item    The SYCL nd_item for barrier synchronisation.
 * @param val     The element contributed by this work-item.
 * @param local_mem Pointer to local memory scratch (size >= block_size).
 * @param tid     Local id of the work-item.
 * @return The exclusive prefix sum: sum of all elements with index < tid.
 */
template <int block_size, typename FloatType>
inline FloatType exclusive_scan_in_wg(
    sycl::nd_item<1>& item, FloatType val, FloatType* local_mem, int tid) {
  local_mem[tid] = val;
  sycl::group_barrier(item.get_group());

  // Up-sweep
  for (int offset = 1; offset < block_size; offset *= 2) {
    if (tid >= offset) {
      local_mem[tid] += local_mem[tid - offset];
    }
    sycl::group_barrier(item.get_group());
  }

  FloatType result = 0;
  if (tid > 0) {
    result = local_mem[tid - 1];
  }
  // Clear last element for correctness of subsequent passes
  if (tid == block_size - 1) {
    local_mem[tid] = 0;
  }
  sycl::group_barrier(item.get_group());
  return result;
}

// ----------- kernel 5: _CSRRowWiseSampleReplaceKernel -----------

template <typename IdType, typename FloatType, int TILE_SIZE>
void _CSRRowWiseSampleReplaceKernel(
    const uint64_t rand_seed, const int64_t num_picks, const int64_t num_rows,
    const IdType* const in_rows, const IdType* const in_ptr,
    const IdType* const in_cols, const IdType* const data,
    const FloatType* const prob, const IdType* const out_ptr,
    const IdType* const cdf_ptr, FloatType* const cdf,
    IdType* const out_rows, IdType* const out_cols, IdType* const out_idxs,
    sycl::nd_item<1> item) {
  int64_t out_row = item.get_group(0) * TILE_SIZE;
  const int64_t last_row =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE,
                num_rows);

  // Each work-item carries its own PCG state for random numbers.
  uint64_t pcg_state =
      rand_seed * item.get_group_range(0) + item.get_group(0) +
      item.get_local_id(0);

  // Local memory for the exclusive scan, replaces cub::BlockScan::TempStorage
  constexpr int local_size = BLOCK_SIZE;
  sycl::local_accessor<FloatType, 1> local_mem(
      sycl::range<1>(local_size), item);

  while (out_row < last_row) {
    const int64_t row = in_rows[out_row];
    const int64_t in_row_start = in_ptr[row];
    const int64_t out_row_start = out_ptr[out_row];
    const int64_t cdf_row_start = cdf_ptr[out_row];
    const int64_t deg = in_ptr[row + 1] - in_row_start;
    const FloatType MIN_THREAD_DATA = static_cast<FloatType>(0.0f);

    if (deg > 0) {
      FloatType running_prefix = MIN_THREAD_DATA;

      // Compute inclusive CDF prefix sum across multiple
      // block-sized segments of the row, using a local-memory
      // exclusive scan + running prefix carried across segments.
      int64_t max_iter =
          (1 + (deg - 1) / BLOCK_SIZE) * BLOCK_SIZE;
      for (int64_t idx = item.get_local_id(0); idx < max_iter;
           idx += BLOCK_SIZE) {
        FloatType thread_data;
        if (idx < deg) {
          _DoubleSlice<IdType, FloatType>(
              prob, data, idx, in_row_start, &thread_data);
        } else {
          thread_data = MIN_THREAD_DATA;
        }
        thread_data = sycl::fmax(thread_data, MIN_THREAD_DATA);

        // Exclusive scan within this block-sized chunk
        FloatType exclusive =
            exclusive_scan_in_wg<BLOCK_SIZE, FloatType>(
                item, thread_data,
                local_mem.get_pointer(), item.get_local_id(0));

        FloatType inclusive = exclusive + thread_data + running_prefix;

        if (idx < deg) {
          cdf[cdf_row_start + idx] = inclusive;
        }

        // Compute the total (inclusive sum) of this chunk so we can
        // add it to running_prefix for the next chunk.  After
        // exclusive_scan_in_wg, the last inclusive value is in
        // local_mem[block_size-2] + the value that was in
        // local_mem[block_size-1] before it was zeroed.  A simpler
        // approach: do a full inclusive scan in local memory.
        FloatType chunk_last = 0;
        {
          // Re-do inclusive scan in local memory for this chunk
          for (int i = 0; i < local_size; ++i) {
            if (static_cast<int>(item.get_local_id(0)) == i) {
              local_mem[i] = thread_data;
            }
          }
          item.barrier(sycl::access::fence_space::local_space);
          for (int offset = 1; offset < local_size; offset *= 2) {
            if (static_cast<int>(item.get_local_id(0)) >= offset) {
              FloatType tmp =
                  local_mem[item.get_local_id(0) - offset];
              item.barrier(sycl::access::fence_space::local_space);
              local_mem[item.get_local_id(0)] += tmp;
              item.barrier(sycl::access::fence_space::local_space);
            } else {
              item.barrier(sycl::access::fence_space::local_space);
              item.barrier(sycl::access::fence_space::local_space);
            }
          }
          item.barrier(sycl::access::fence_space::local_space);
          chunk_last = local_mem[local_size - 1];
        }

        running_prefix += chunk_last;
      }
      item.barrier(sycl::access::fence_space::local_space);

      for (int64_t idx = item.get_local_id(0); idx < num_picks;
           idx += BLOCK_SIZE) {
        FloatType sum = cdf[cdf_row_start + deg - 1];

        // PCG uniform random
        pcg_state =
            pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd =
            (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        FloatType rand = static_cast<FloatType>(
            static_cast<float>(rnd) / static_cast<float>(0xFFFFFFFFu) *
            sum);

        // Binary search for the first element in CDF > rand
        // (equivalent to cub::UpperBound)
        int64_t item_idx = deg;
        {
          int64_t l = 0, r = deg;
          while (l < r) {
            int64_t m = l + (r - l) / 2;
            if (rand >= cdf[cdf_row_start + m]) {
              l = m + 1;
            } else {
              r = m;
            }
          }
          item_idx = sycl::min(l, deg - 1);
        }

        const int64_t in_idx = in_row_start + item_idx;
        const int64_t out_idx = out_row_start + idx;
        out_rows[out_idx] = static_cast<IdType>(row);
        out_cols[out_idx] = in_cols[in_idx];
        out_idxs[out_idx] =
            static_cast<IdType>(data ? data[in_idx] : in_idx);
      }
    }
    out_row += 1;
  }
}

// ----------- kernel 6: _GenerateFlagsKernel -----------

template <typename IdType, typename DType, typename BoolType>
void _GenerateFlagsKernel(
    int64_t n, const IdType* idx, const DType* values, DType criteria,
    BoolType* output, sycl::nd_item<1> item) {
  int tx =
      item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  const int stride_x =
      item.get_group_range(0) * item.get_local_range(0);
  while (tx < n) {
    output[tx] = (values[idx ? idx[tx] : tx] != criteria);
    tx += stride_x;
  }
}

}  // namespace

// ----------- host-side launcher: _CSRRowWiseSampling -----------

template <DGLDeviceType XPU, typename IdType, typename FloatType>
COOMatrix _CSRRowWiseSampling(
    const CSRMatrix& mat, const IdArray& rows, int64_t num_picks,
    const FloatArray& prob, bool replace) {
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
  const FloatType* prob_data = static_cast<FloatType*>(prob->data);

  IdType* out_deg = static_cast<IdType*>(
      device->AllocWorkspace(ctx, (num_rows + 1) * sizeof(IdType)));
  IdType* temp_deg = static_cast<IdType*>(
      device->AllocWorkspace(ctx, (num_rows + 1) * sizeof(IdType)));

  // Launch degree kernel
  {
    const int nt = 512;
    const int nb = (num_rows + nt - 1) / nt;
    if (replace) {
      SYCL_KERNEL_CALL(
          (_CSRRowWiseSampleDegreeReplaceKernel<IdType>), nb, nt, 0, queue,
          num_picks, num_rows, slice_rows, in_ptr, out_deg, temp_deg, item);
    } else {
      SYCL_KERNEL_CALL(
          (_CSRRowWiseSampleDegreeKernel<IdType>), nb, nt, 0, queue, num_picks,
          num_rows, slice_rows, in_ptr, out_deg, temp_deg, item);
    }
  }

  // Host-side exclusive scan for temp_ptr and out_ptr
  IdType* temp_ptr = static_cast<IdType*>(
      device->AllocWorkspace(ctx, (num_rows + 1) * sizeof(IdType)));

  // Read temp_deg to host for prefix-sum
  std::vector<IdType> host_temp_deg(num_rows + 1);
  device->CopyDataFromTo(
      temp_deg, 0, host_temp_deg.data(), 0,
      (num_rows + 1) * sizeof(IdType), ctx, DGLContext{kDGLCPU, 0},
      DGLDataTypeTraits<IdType>::dtype);
  device->StreamSync(ctx, queue);

  IdType temp_len = 0;
  {
    IdType running = 0;
    for (int64_t i = 0; i < num_rows + 1; ++i) {
      IdType val = host_temp_deg[i];
      host_temp_deg[i] = running;
      running += val;
    }
    temp_len = running;
    device->CopyDataFromTo(
        host_temp_deg.data(), 0, temp_ptr, 0,
        (num_rows + 1) * sizeof(IdType), DGLContext{kDGLCPU, 0}, ctx,
        DGLDataTypeTraits<IdType>::dtype);
  }
  device->FreeWorkspace(ctx, temp_deg);

  // Host-side exclusive scan for out_ptr
  IdType* out_ptr = static_cast<IdType*>(
      device->AllocWorkspace(ctx, (num_rows + 1) * sizeof(IdType)));
  std::vector<IdType> host_out_deg(num_rows + 1);
  device->CopyDataFromTo(
      out_deg, 0, host_out_deg.data(), 0,
      (num_rows + 1) * sizeof(IdType), ctx, DGLContext{kDGLCPU, 0},
      DGLDataTypeTraits<IdType>::dtype);
  device->StreamSync(ctx, queue);

  IdType new_len = 0;
  {
    IdType running = 0;
    for (int64_t i = 0; i < num_rows + 1; ++i) {
      IdType val = host_out_deg[i];
      host_out_deg[i] = running;
      running += val;
    }
    new_len = running;
    device->CopyDataFromTo(
        host_out_deg.data(), 0, out_ptr, 0,
        (num_rows + 1) * sizeof(IdType), DGLContext{kDGLCPU, 0}, ctx,
        DGLDataTypeTraits<IdType>::dtype);
  }
  device->FreeWorkspace(ctx, out_deg);

  const uint64_t rand_seed =
      RandomEngine::ThreadLocal()->RandInt(1000000000);

  constexpr int TILE_SIZE = 128 / BLOCK_SIZE;

  if (replace) {
    FloatType* temp = static_cast<FloatType*>(
        device->AllocWorkspace(ctx, temp_len * sizeof(FloatType)));

    const int nb = (num_rows + TILE_SIZE - 1) / TILE_SIZE;
    SYCL_KERNEL_CALL(
        (_CSRRowWiseSampleReplaceKernel<IdType, FloatType, TILE_SIZE>), nb,
        BLOCK_SIZE, 0, queue, rand_seed, num_picks, num_rows, slice_rows,
        in_ptr, in_cols, data, prob_data, out_ptr, temp_ptr, temp, out_rows,
        out_cols, out_idxs, item);

    device->FreeWorkspace(ctx, temp);
  } else {
    IdType* temp_idxs = static_cast<IdType*>(
        device->AllocWorkspace(ctx, (temp_len) * sizeof(IdType)));
    FloatType* temp = static_cast<FloatType*>(
        device->AllocWorkspace(ctx, temp_len * sizeof(FloatType)));

    // Compute A-Res values
    const int nb = (num_rows + TILE_SIZE - 1) / TILE_SIZE;
    SYCL_KERNEL_CALL(
        (_CSRAResValueKernel<IdType, FloatType, TILE_SIZE>), nb, BLOCK_SIZE, 0,
        queue, rand_seed, num_picks, num_rows, slice_rows, in_ptr, data,
        prob_data, temp_ptr, temp_idxs, temp, item);

    // Sort A-Res values on host (simplified: the original CUDA code uses
    // cub::DeviceSegmentedSort::SortPairsDescending — we sort each segment
    // on the host as a pragmatic fallback that is correct, albeit slower
    // for large datasets.  A device-side segmented sort can be added later
    // as an optimisation.)
    device->StreamSync(ctx, queue);

    std::vector<FloatType> host_temp(temp_len);
    std::vector<IdType> host_temp_idxs(temp_len);
    std::vector<IdType> host_temp_ptr(num_rows + 1);

    device->CopyDataFromTo(
        temp, 0, host_temp.data(), 0, temp_len * sizeof(FloatType), ctx,
        DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<FloatType>::dtype);
    device->CopyDataFromTo(
        temp_idxs, 0, host_temp_idxs.data(), 0,
        temp_len * sizeof(IdType), ctx, DGLContext{kDGLCPU, 0},
        DGLDataTypeTraits<IdType>::dtype);
    device->CopyDataFromTo(
        temp_ptr, 0, host_temp_ptr.data(), 0,
        (num_rows + 1) * sizeof(IdType), ctx, DGLContext{kDGLCPU, 0},
        DGLDataTypeTraits<IdType>::dtype);
    device->StreamSync(ctx, queue);

    // Sort each segment in descending order by A-Res value
    for (int64_t seg = 0; seg < num_rows; ++seg) {
      IdType start = host_temp_ptr[seg];
      IdType end = host_temp_ptr[seg + 1];
      if (start < end) {
        // Create index array and sort by A-Res descending
        std::vector<std::pair<FloatType, IdType>> pairs(end - start);
        for (IdType j = start; j < end; ++j) {
          pairs[j - start] = {host_temp[j], host_temp_idxs[j]};
        }
        std::sort(pairs.begin(), pairs.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        for (IdType j = start; j < end; ++j) {
          host_temp[j] = pairs[j - start].first;
          host_temp_idxs[j] = pairs[j - start].second;
        }
      }
    }

    // Write sorted results back to device
    FloatType* sort_temp = static_cast<FloatType*>(
        device->AllocWorkspace(ctx, temp_len * sizeof(FloatType)));
    IdType* sort_temp_idxs = static_cast<IdType*>(
        device->AllocWorkspace(ctx, temp_len * sizeof(IdType)));

    device->CopyDataFromTo(
        host_temp.data(), 0, sort_temp, 0,
        temp_len * sizeof(FloatType), DGLContext{kDGLCPU, 0}, ctx,
        DGLDataTypeTraits<FloatType>::dtype);
    device->CopyDataFromTo(
        host_temp_idxs.data(), 0, sort_temp_idxs, 0,
        temp_len * sizeof(IdType), DGLContext{kDGLCPU, 0}, ctx,
        DGLDataTypeTraits<IdType>::dtype);
    device->StreamSync(ctx, queue);
    device->FreeWorkspace(ctx, temp);
    device->FreeWorkspace(ctx, temp_idxs);

    // Select top-num_picks as results
    SYCL_KERNEL_CALL(
        (_CSRRowWiseSampleKernel<IdType, FloatType, TILE_SIZE>), nb, BLOCK_SIZE,
        0, queue, num_picks, num_rows, slice_rows, in_ptr, in_cols, data,
        out_ptr, temp_ptr, sort_temp_idxs, out_rows, out_cols, out_idxs, item);

    device->FreeWorkspace(ctx, sort_temp);
    device->FreeWorkspace(ctx, sort_temp_idxs);
  }

  device->FreeWorkspace(ctx, temp_ptr);
  device->FreeWorkspace(ctx, out_ptr);

  picked_row = picked_row.CreateView({new_len}, picked_row->dtype);
  picked_col = picked_col.CreateView({new_len}, picked_col->dtype);
  picked_idx = picked_idx.CreateView({new_len}, picked_idx->dtype);

  return COOMatrix(
      mat.num_rows, mat.num_cols, picked_row, picked_col, picked_idx);
}

// ----------- public entry: CSRRowWiseSampling -----------

template <DGLDeviceType XPU, typename IdType, typename DType>
COOMatrix CSRRowWiseSampling(
    CSRMatrix mat, IdArray rows, int64_t num_picks, FloatArray prob,
    bool replace) {
  COOMatrix result;
  if (num_picks == -1) {
    COOMatrix coo = CSRToCOO(CSRSliceRows(mat, rows), false);
    IdArray sliced_rows = IndexSelect(rows, coo.row);
    result =
        COOMatrix(mat.num_rows, mat.num_cols, sliced_rows, coo.col, coo.data);
  } else {
    result = _CSRRowWiseSampling<XPU, IdType, DType>(
        mat, rows, num_picks, prob, replace);
  }
  // Remove entries with zero probability after sampling
  return _COORemoveIf<XPU, IdType, DType>(result, prob, static_cast<DType>(0));
}

// COOGeneralRemoveIf and _COORemoveIf

template <DGLDeviceType XPU, typename IdType, typename DType, typename MaskGen>
COOMatrix COOGeneralRemoveIf(const COOMatrix& coo, MaskGen maskgen) {
  const auto idtype = coo.row->dtype;
  const auto ctx = coo.row->ctx;
  const int64_t nnz = coo.row->shape[0];
  const IdType* row = coo.row.Ptr<IdType>();
  const IdType* col = coo.col.Ptr<IdType>();
  const IdArray& eid =
      COOHasData(coo) ? coo.data : Range(0, nnz, sizeof(IdType) * 8, ctx);
  const IdType* data = coo.data.Ptr<IdType>();
  IdArray new_row = IdArray::Empty({nnz}, idtype, ctx);
  IdArray new_col = IdArray::Empty({nnz}, idtype, ctx);
  IdArray new_eid = IdArray::Empty({nnz}, idtype, ctx);
  IdType* new_row_data = new_row.Ptr<IdType>();
  IdType* new_col_data = new_col.Ptr<IdType>();
  IdType* new_eid_data = new_eid.Ptr<IdType>();
  auto& queue = runtime::getCurrentSYCLQueue();
  auto device = runtime::DeviceAPI::Get(ctx);

  int8_t* flags =
      static_cast<int8_t*>(device->AllocWorkspace(ctx, nnz));
  int nt = dgl::sycl::FindNumThreads(nnz);
  int64_t nb = (nnz + nt - 1) / nt;

  maskgen(nb, nt, queue, nnz, data, flags);

  int64_t* rst =
      static_cast<int64_t*>(device->AllocWorkspace(ctx, sizeof(int64_t)));

  // Host-side MaskSelect: copy flags to host, do the selection
  device->StreamSync(ctx, queue);
  std::vector<int8_t> host_flags(nnz);
  device->CopyDataFromTo(
      flags, 0, host_flags.data(), 0, nnz * sizeof(int8_t), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<int8_t>::dtype);
  device->StreamSync(ctx, queue);

  std::vector<IdType> host_row(nnz), host_col(nnz), host_eid(nnz);
  device->CopyDataFromTo(
      row, 0, host_row.data(), 0, nnz * sizeof(IdType), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<IdType>::dtype);
  device->CopyDataFromTo(
      col, 0, host_col.data(), 0, nnz * sizeof(IdType), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<IdType>::dtype);
  device->CopyDataFromTo(
      data, 0, host_eid.data(), 0, nnz * sizeof(IdType), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<IdType>::dtype);
  device->StreamSync(ctx, queue);

  int64_t write_idx = 0;
  for (int64_t i = 0; i < nnz; ++i) {
    if (host_flags[i]) {
      new_row_data[write_idx] = host_row[i];
      new_col_data[write_idx] = host_col[i];
      new_eid_data[write_idx] = host_eid[i];
      ++write_idx;
    }
  }

  int64_t new_len = write_idx;
  device->CopyDataFromTo(
      &new_len, 0, rst, 0, sizeof(int64_t), DGLContext{kDGLCPU, 0}, ctx,
      DGLDataTypeTraits<int64_t>::dtype);

  device->FreeWorkspace(ctx, flags);
  device->FreeWorkspace(ctx, rst);

  return COOMatrix(
      coo.num_rows, coo.num_cols, new_row.CreateView({new_len}, idtype, 0),
      new_col.CreateView({new_len}, idtype, 0),
      new_eid.CreateView({new_len}, idtype, 0));
}

template <DGLDeviceType XPU, typename IdType, typename DType>
COOMatrix _COORemoveIf(
    const COOMatrix& coo, const NDArray& values, DType criteria) {
  const DType* val = values.Ptr<DType>();
  auto maskgen = [val, criteria](
                     int nb, int nt, sycl::queue& queue, int64_t nnz,
                     const IdType* data, int8_t* flags) {
    SYCL_KERNEL_CALL(
        (_GenerateFlagsKernel<IdType, DType, int8_t>), nb, nt, 0, queue, nnz,
        data, val, criteria, flags, item);
  };
  return COOGeneralRemoveIf<XPU, IdType, DType, decltype(maskgen)>(
      coo, maskgen);
}

// ----------- explicit instantiations -----------

template COOMatrix CSRRowWiseSampling<kDGLSYCL, int32_t, float>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int64_t, float>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int32_t, double>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int64_t, double>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int32_t, int8_t>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int64_t, int8_t>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int32_t, uint8_t>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);
template COOMatrix CSRRowWiseSampling<kDGLSYCL, int64_t, uint8_t>(
    CSRMatrix, IdArray, int64_t, FloatArray, bool);

}  // namespace impl
}  // namespace aten
}  // namespace dgl