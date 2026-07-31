/**
 *  Copyright (c) 2024 by Contributors
 * @file ndarray_partition.h
 * @brief Operations on partition implemented in SYCL.
 *
 * Ported from src/partition/cuda/partition_op.cu.
 * All kernels are simple 1D data-parallel.
 */

#include <dgl/runtime/device_api.h>

#include <cmath>

#include "../../runtime/sycl/sycl_common.h"
#include "../../runtime/workspace.h"
#include "../partition_op.h"

using namespace dgl::runtime;

namespace dgl {
namespace partition {
namespace impl {

namespace {

template <typename IdType>
void _MapProcByRemainderKernel(
    const IdType* const global, const int64_t num_elements,
    const int64_t num_parts, IdType* const part_id,
    sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    part_id[idx] = global[idx] % static_cast<IdType>(num_parts);
  }
}

template <typename IdType>
void _MapProcByMaskRemainderKernel(
    const IdType* const global, const int64_t num_elements, const IdType mask,
    IdType* const part_id, sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    part_id[idx] = global[idx] & mask;
  }
}

template <typename IdType>
void _MapLocalIndexByRemainderKernel(
    const IdType* const global, const int64_t num_elements, const int num_parts,
    IdType* const local, sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    local[idx] = global[idx] / static_cast<IdType>(num_parts);
  }
}

template <typename IdType>
void _MapGlobalIndexByRemainderKernel(
    const IdType* const local, const int part_id, const int64_t num_elements,
    const int num_parts, IdType* const global, sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    global[idx] = local[idx] * static_cast<IdType>(num_parts)
        + static_cast<IdType>(part_id);
  }
}

template <typename RangeType>
RangeType _SearchRange(
    const RangeType* const range, const int num_parts, const RangeType target) {
  int start = 0;
  int end = num_parts;
  int cur = (end + start) / 2;

  while (start + 1 < end) {
    if (target < range[cur]) {
      end = cur;
    } else {
      start = cur;
    }
    cur = (start + end) / 2;
  }

  return cur;
}

template <typename IdType, typename RangeType>
void _MapProcByRangeKernel(
    const RangeType* const range, const IdType* const global,
    const int64_t num_elements, const int64_t num_parts,
    IdType* const part_id, sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    part_id[idx] = static_cast<IdType>(_SearchRange(
        range, static_cast<int>(num_parts),
        static_cast<RangeType>(global[idx])));
  }
}

template <typename IdType, typename RangeType>
void _MapLocalIndexByRangeKernel(
    const RangeType* const range, const IdType* const global,
    const int64_t num_elements, const int num_parts, IdType* const local,
    sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    const int proc = _SearchRange(
        range, num_parts, static_cast<RangeType>(global[idx]));
    local[idx] = global[idx] - static_cast<IdType>(range[proc]);
  }
}

template <typename IdType, typename RangeType>
void _MapGlobalIndexByRangeKernel(
    const RangeType* const range, const IdType* const local, const int part_id,
    const int64_t num_elements, const int num_parts, IdType* const global,
    sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < num_elements) {
    global[idx] = local[idx] + static_cast<IdType>(range[part_id]);
  }
}

}  // namespace

// Remainder Based Partition Operations

template <DGLDeviceType XPU, typename IdType>
std::pair<IdArray, NDArray> GeneratePermutationFromRemainder(
    int64_t array_size, int num_parts, IdArray in_idx) {
  std::pair<IdArray, NDArray> result;

  const auto& ctx = in_idx->ctx;
  auto device = DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();

  const int64_t num_in = in_idx->shape[0];

  CHECK_GE(num_parts, 1) << "The number of partitions (" << num_parts
                         << ") must be at least 1.";
  if (num_parts == 1) {
    result.first = aten::Range(0, num_in, sizeof(IdType) * 8, ctx);
    result.second = aten::Full(0, num_parts, sizeof(int64_t) * 8, ctx);
    return result;
  }

  result.first = aten::NewIdArray(num_in, ctx, sizeof(IdType) * 8);
  result.second = aten::Full(0, num_parts, sizeof(int64_t) * 8, ctx);
  int64_t* out_counts = static_cast<int64_t*>(result.second->data);
  if (num_in == 0) {
    return result;
  }

  const int64_t part_bits =
      static_cast<int64_t>(std::ceil(std::log2(num_parts)));

  // First, generate a mapping of indexes to processors
  Workspace<IdType> proc_id_in(device, ctx, num_in);
  {
    const int nt = 256;
    const int nb = (num_in + nt - 1) / nt;

    if (num_parts < (1 << part_bits)) {
      SYCL_KERNEL_CALL(
          (_MapProcByRemainderKernel<IdType>), nb, nt, 0, queue,
          static_cast<const IdType*>(in_idx->data), num_in,
          static_cast<int64_t>(num_parts), proc_id_in.get(), item);
    } else {
      SYCL_KERNEL_CALL(
          (_MapProcByMaskRemainderKernel<IdType>), nb, nt, 0, queue,
          static_cast<const IdType*>(in_idx->data), num_in,
          static_cast<IdType>(num_parts - 1), proc_id_in.get(), item);
    }
  }

  // Create a permutation array that groups processors together by
  // performing a radix sort (device-side insertion sort as a simple
  // replacement for CUB DeviceRadixSort).
  Workspace<IdType> proc_id_out(device, ctx, num_in);
  IdType* perm_out = static_cast<IdType*>(result.first->data);
  {
    IdArray perm_in = aten::Range(0, num_in, sizeof(IdType) * 8, ctx);

    device->CopyDataFromTo(
        proc_id_in.get(), 0, proc_id_out.get(), 0, num_in * sizeof(IdType),
        ctx, ctx, DGLDataTypeTraits<IdType>::dtype);
    device->CopyDataFromTo(
        perm_in->data, 0, perm_out, 0, num_in * sizeof(IdType),
        ctx, ctx, DGLDataTypeTraits<IdType>::dtype);

    queue
        .submit([&](sycl::handler& cgh) {
          auto* keys = proc_id_out.get();
          auto* vals = perm_out;
          cgh.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            for (int64_t i = 1; i < num_in; ++i) {
              IdType key_i = keys[i];
              IdType val_i = vals[i];
              int64_t j = i;
              while (j > 0 && keys[j - 1] > key_i) {
                keys[j] = keys[j - 1];
                vals[j] = vals[j - 1];
                --j;
              }
              if (j != i) {
                keys[j] = key_i;
                vals[j] = val_i;
              }
            }
          });
        })
        .wait();
  }
  proc_id_in.free();

  // Count the number of values for each processor
  {
    using AtomicCount = unsigned long long;  // NOLINT
    static_assert(
        sizeof(AtomicCount) == sizeof(*out_counts),
        "AtomicCount must be the same width as int64_t for atomic operations");

    auto* tmp_hist = static_cast<int64_t*>(
        device->AllocWorkspace(ctx, (num_parts + 1) * sizeof(int64_t)));
    device->CopyDataFromTo(
        out_counts, 0, tmp_hist, 0, (num_parts + 1) * sizeof(int64_t),
        ctx, ctx, DGLDataTypeTraits<int64_t>::dtype);

    queue
        .submit([&](sycl::handler& cgh) {
          auto* hist = reinterpret_cast<AtomicCount*>(tmp_hist);
          auto* keys = proc_id_out.get();
          const int64_t n = num_in;
          cgh.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            for (int64_t i = 0; i < n; ++i) {
              sycl::atomic_ref<
                  AtomicCount, sycl::memory_order::relaxed,
                  sycl::memory_scope::device,
                  sycl::access::address_space::global_space>
                  aout(hist[static_cast<int>(keys[i])]);
              aout.fetch_add(static_cast<AtomicCount>(1));
            }
          });
        })
        .wait();

    device->CopyDataFromTo(
        tmp_hist, 0, out_counts, 0, (num_parts + 1) * sizeof(int64_t),
        ctx, ctx, DGLDataTypeTraits<int64_t>::dtype);
    device->FreeWorkspace(ctx, tmp_hist);
  }

  return result;
}

template std::pair<IdArray, NDArray> GeneratePermutationFromRemainder<
    kDGLSYCL, int32_t>(int64_t array_size, int num_parts, IdArray in_idx);
template std::pair<IdArray, NDArray> GeneratePermutationFromRemainder<
    kDGLSYCL, int64_t>(int64_t array_size, int num_parts, IdArray in_idx);

template <DGLDeviceType XPU, typename IdType>
IdArray MapToLocalFromRemainder(const int num_parts, IdArray global_idx) {
  const auto& ctx = global_idx->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();

  if (num_parts > 1) {
    IdArray local_idx =
        aten::NewIdArray(global_idx->shape[0], ctx, sizeof(IdType) * 8);

    const int nt = 128;
    const int64_t nb = (global_idx->shape[0] + nt - 1) / nt;

    SYCL_KERNEL_CALL(
        (_MapLocalIndexByRemainderKernel<IdType>), nb, nt, 0, queue,
        static_cast<const IdType*>(global_idx->data), global_idx->shape[0],
        num_parts, static_cast<IdType*>(local_idx->data), item);

    return local_idx;
  } else {
    return global_idx;
  }
}

template IdArray MapToLocalFromRemainder<kDGLSYCL, int32_t>(
    int num_parts, IdArray in_idx);
template IdArray MapToLocalFromRemainder<kDGLSYCL, int64_t>(
    int num_parts, IdArray in_idx);

template <DGLDeviceType XPU, typename IdType>
IdArray MapToGlobalFromRemainder(
    const int num_parts, IdArray local_idx, const int part_id) {
  CHECK_LT(part_id, num_parts)
      << "Invalid partition id " << part_id << "/" << num_parts;
  CHECK_GE(part_id, 0) << "Invalid partition id " << part_id << "/"
                       << num_parts;

  const auto& ctx = local_idx->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();

  if (num_parts > 1) {
    IdArray global_idx =
        aten::NewIdArray(local_idx->shape[0], ctx, sizeof(IdType) * 8);

    const int nt = 128;
    const int64_t nb = (local_idx->shape[0] + nt - 1) / nt;

    SYCL_KERNEL_CALL(
        (_MapGlobalIndexByRemainderKernel<IdType>), nb, nt, 0, queue,
        static_cast<const IdType*>(local_idx->data), part_id,
        global_idx->shape[0], num_parts,
        static_cast<IdType*>(global_idx->data), item);

    return global_idx;
  } else {
    return local_idx;
  }
}

template IdArray MapToGlobalFromRemainder<kDGLSYCL, int32_t>(
    int num_parts, IdArray in_idx, int part_id);
template IdArray MapToGlobalFromRemainder<kDGLSYCL, int64_t>(
    int num_parts, IdArray in_idx, int part_id);

// Range Based Partition Operations

template <DGLDeviceType XPU, typename IdType, typename RangeType>
std::pair<IdArray, NDArray> GeneratePermutationFromRange(
    int64_t array_size, int num_parts, IdArray range, IdArray in_idx) {
  std::pair<IdArray, NDArray> result;

  const auto& ctx = in_idx->ctx;
  auto device = DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();

  const int64_t num_in = in_idx->shape[0];

  CHECK_GE(num_parts, 1) << "The number of partitions (" << num_parts
                         << ") must be at least 1.";
  if (num_parts == 1) {
    result.first = aten::Range(0, num_in, sizeof(IdType) * 8, ctx);
    result.second = aten::Full(0, num_parts, sizeof(int64_t) * 8, ctx);
    return result;
  }

  result.first = aten::NewIdArray(num_in, ctx, sizeof(IdType) * 8);
  result.second = aten::Full(0, num_parts, sizeof(int64_t) * 8, ctx);
  int64_t* out_counts = static_cast<int64_t*>(result.second->data);
  if (num_in == 0) {
    return result;
  }

  const int64_t part_bits =
      static_cast<int64_t>(std::ceil(std::log2(num_parts)));

  Workspace<IdType> proc_id_in(device, ctx, num_in);
  {
    const int nt = 256;
    const int nb = (num_in + nt - 1) / nt;

    SYCL_KERNEL_CALL(
        (_MapProcByRangeKernel<IdType, RangeType>), nb, nt, 0, queue,
        static_cast<const RangeType*>(range->data),
        static_cast<const IdType*>(in_idx->data), num_in,
        static_cast<int64_t>(num_parts), proc_id_in.get(), item);
  }

  Workspace<IdType> proc_id_out(device, ctx, num_in);
  IdType* perm_out = static_cast<IdType*>(result.first->data);
  {
    IdArray perm_in = aten::Range(0, num_in, sizeof(IdType) * 8, ctx);

    device->CopyDataFromTo(
        proc_id_in.get(), 0, proc_id_out.get(), 0, num_in * sizeof(IdType),
        ctx, ctx, DGLDataTypeTraits<IdType>::dtype);
    device->CopyDataFromTo(
        perm_in->data, 0, perm_out, 0, num_in * sizeof(IdType),
        ctx, ctx, DGLDataTypeTraits<IdType>::dtype);

    queue
        .submit([&](sycl::handler& cgh) {
          auto* keys = proc_id_out.get();
          auto* vals = perm_out;
          cgh.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            for (int64_t i = 1; i < num_in; ++i) {
              IdType key_i = keys[i];
              IdType val_i = vals[i];
              int64_t j = i;
              while (j > 0 && keys[j - 1] > key_i) {
                keys[j] = keys[j - 1];
                vals[j] = vals[j - 1];
                --j;
              }
              if (j != i) {
                keys[j] = key_i;
                vals[j] = val_i;
              }
            }
          });
        })
        .wait();
  }
  proc_id_in.free();

  {
    using AtomicCount = unsigned long long;  // NOLINT
    static_assert(
        sizeof(AtomicCount) == sizeof(*out_counts),
        "AtomicCount must be the same width as int64_t for atomic operations");

    auto* tmp_hist = static_cast<int64_t*>(
        device->AllocWorkspace(ctx, (num_parts + 1) * sizeof(int64_t)));
    device->CopyDataFromTo(
        out_counts, 0, tmp_hist, 0, (num_parts + 1) * sizeof(int64_t),
        ctx, ctx, DGLDataTypeTraits<int64_t>::dtype);

    queue
        .submit([&](sycl::handler& cgh) {
          auto* hist = reinterpret_cast<AtomicCount*>(tmp_hist);
          auto* keys = proc_id_out.get();
          const int64_t n = num_in;
          cgh.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) {
            for (int64_t i = 0; i < n; ++i) {
              sycl::atomic_ref<
                  AtomicCount, sycl::memory_order::relaxed,
                  sycl::memory_scope::device,
                  sycl::access::address_space::global_space>
                  aout(hist[static_cast<int>(keys[i])]);
              aout.fetch_add(static_cast<AtomicCount>(1));
            }
          });
        })
        .wait();

    device->CopyDataFromTo(
        tmp_hist, 0, out_counts, 0, (num_parts + 1) * sizeof(int64_t),
        ctx, ctx, DGLDataTypeTraits<int64_t>::dtype);
    device->FreeWorkspace(ctx, tmp_hist);
  }

  return result;
}

template std::pair<IdArray, NDArray>
GeneratePermutationFromRange<kDGLSYCL, int32_t, int32_t>(
    int64_t array_size, int num_parts, IdArray range, IdArray in_idx);
template std::pair<IdArray, NDArray>
GeneratePermutationFromRange<kDGLSYCL, int64_t, int32_t>(
    int64_t array_size, int num_parts, IdArray range, IdArray in_idx);
template std::pair<IdArray, NDArray>
GeneratePermutationFromRange<kDGLSYCL, int32_t, int64_t>(
    int64_t array_size, int num_parts, IdArray range, IdArray in_idx);
template std::pair<IdArray, NDArray>
GeneratePermutationFromRange<kDGLSYCL, int64_t, int64_t>(
    int64_t array_size, int num_parts, IdArray range, IdArray in_idx);

template <DGLDeviceType XPU, typename IdType, typename RangeType>
IdArray MapToLocalFromRange(
    const int num_parts, IdArray range, IdArray global_idx) {
  const auto& ctx = global_idx->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();

  if (num_parts > 1 && global_idx->shape[0] > 0) {
    IdArray local_idx =
        aten::NewIdArray(global_idx->shape[0], ctx, sizeof(IdType) * 8);

    const int nt = 128;
    const int64_t nb = (global_idx->shape[0] + nt - 1) / nt;

    SYCL_KERNEL_CALL(
        (_MapLocalIndexByRangeKernel<IdType, RangeType>), nb, nt, 0, queue,
        static_cast<const RangeType*>(range->data),
        static_cast<const IdType*>(global_idx->data), global_idx->shape[0],
        num_parts, static_cast<IdType*>(local_idx->data), item);

    return local_idx;
  } else {
    return global_idx;
  }
}

template IdArray MapToLocalFromRange<kDGLSYCL, int32_t, int32_t>(
    int num_parts, IdArray range, IdArray in_idx);
template IdArray MapToLocalFromRange<kDGLSYCL, int64_t, int32_t>(
    int num_parts, IdArray range, IdArray in_idx);
template IdArray MapToLocalFromRange<kDGLSYCL, int32_t, int64_t>(
    int num_parts, IdArray range, IdArray in_idx);
template IdArray MapToLocalFromRange<kDGLSYCL, int64_t, int64_t>(
    int num_parts, IdArray range, IdArray in_idx);

template <DGLDeviceType XPU, typename IdType, typename RangeType>
IdArray MapToGlobalFromRange(
    const int num_parts, IdArray range, IdArray local_idx, const int part_id) {
  CHECK_LT(part_id, num_parts)
      << "Invalid partition id " << part_id << "/" << num_parts;
  CHECK_GE(part_id, 0) << "Invalid partition id " << part_id << "/"
                       << num_parts;

  const auto& ctx = local_idx->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();

  if (num_parts > 1 && local_idx->shape[0] > 0) {
    IdArray global_idx =
        aten::NewIdArray(local_idx->shape[0], ctx, sizeof(IdType) * 8);

    const int nt = 128;
    const int64_t nb = (local_idx->shape[0] + nt - 1) / nt;

    SYCL_KERNEL_CALL(
        (_MapGlobalIndexByRangeKernel<IdType, RangeType>), nb, nt, 0, queue,
        static_cast<const RangeType*>(range->data),
        static_cast<const IdType*>(local_idx->data), part_id,
        global_idx->shape[0], num_parts,
        static_cast<IdType*>(global_idx->data), item);

    return global_idx;
  } else {
    return local_idx;
  }
}

template IdArray MapToGlobalFromRange<kDGLSYCL, int32_t, int32_t>(
    int num_parts, IdArray range, IdArray in_idx, int part_id);
template IdArray MapToGlobalFromRange<kDGLSYCL, int64_t, int32_t>(
    int num_parts, IdArray range, IdArray in_idx, int part_id);
template IdArray MapToGlobalFromRange<kDGLSYCL, int32_t, int64_t>(
    int num_parts, IdArray range, IdArray in_idx, int part_id);
template IdArray MapToGlobalFromRange<kDGLSYCL, int64_t, int64_t>(
    int num_parts, IdArray range, IdArray in_idx, int part_id);

}  // namespace impl
}  // namespace partition
}  // namespace dgl