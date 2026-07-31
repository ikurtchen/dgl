/**
 *   Copyright (c) 2024 by Contributors
 * @file sycl/neighbor_sampler.cpp
 * @brief Neighbor sampling implementation on SYCL.
 */

#include <c10/core/ScalarType.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>

namespace graphbolt {
namespace ops {

constexpr int BLOCK_SIZE = 128;

__device__ inline int64_t AtomicMax(int64_t* const address, const int64_t val) {
  using Type = unsigned long long int;  // NOLINT
  static_assert(sizeof(Type) == sizeof(int64_t), "Type width must match");
  auto ref = sycl::atomic_ref<
      Type, sycl::memory_order::relaxed, sycl::memory_scope::device,
      sycl::access::address_space::global_space>(
      *reinterpret_cast<Type*>(address));
  return ref.fetch_max(static_cast<Type>(val));
}

__device__ inline int32_t AtomicMax(int32_t* const address, const int32_t val) {
  using Type = int;  // NOLINT
  static_assert(sizeof(Type) == sizeof(int32_t), "Type width must match");
  auto ref = sycl::atomic_ref<
      Type, sycl::memory_order::relaxed, sycl::memory_scope::device,
      sycl::access::address_space::global_space>(
      *reinterpret_cast<Type*>(address));
  return ref.fetch_max(static_cast<Type>(val));
}

template <typename indptr_t, typename indices_t>
void _ComputeRandomsNS(
    const int64_t num_edges, const indptr_t* const sliced_indptr,
    const indptr_t* const sub_indptr, const indptr_t* const output_indptr,
    const indices_t* const csr_rows, const uint64_t random_seed,
    indptr_t* edge_ids, sycl::nd_item<1> item) {
  int64_t i = item.get_group_linear_id() * item.get_local_range(0) + item.get_local_id(0);
  const int stride = item.get_group_range(0) * item.get_local_range(0);

  uint64_t pcg_state = random_seed ^ i;

  while (i < num_edges) {
    const auto row_position = csr_rows[i];
    const auto row_offset = i - sub_indptr[row_position];
    const auto output_offset = output_indptr[row_position];
    const auto fanout = output_indptr[row_position + 1] - output_offset;

    pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = static_cast<uint32_t>((pcg_state >> 18u) ^ pcg_state) >> 27u;
    uint32_t rot = static_cast<uint32_t>(pcg_state >> 59u);
    uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));

    const auto rnd_mod = row_offset < fanout ? row_offset : rnd % (row_offset + 1);
    if (rnd_mod < fanout) {
      const indptr_t edge_id =
          row_offset + (sliced_indptr ? sliced_indptr[row_position] : 0);
      AtomicMax(edge_ids + output_offset + rnd_mod, edge_id);
    }

    i += stride;
  }
}

template <
    typename float_t, typename indptr_t, typename indices_t, typename weights_t,
    typename edge_id_t>
void _ComputeRandoms(
    const int64_t num_edges, const indptr_t* const sliced_indptr,
    const indptr_t* const sub_indptr, const indices_t* const csr_rows,
    const weights_t* const sliced_weights, const indices_t* const indices,
    const int64_t random_seed1, const int64_t random_seed2,
    float_t* random_arr, edge_id_t* edge_ids,
    sycl::nd_item<1> item) {
  int64_t i = item.get_group_linear_id() * item.get_local_range(0) + item.get_local_id(0);
  const int stride = item.get_group_range(0) * item.get_local_range(0);
  const auto labor = indices != nullptr;
  const float_t inf =
      static_cast<float_t>(std::numeric_limits<float>::infinity());

  while (i < num_edges) {
    const auto row_position = csr_rows[i];
    const auto row_offset = i - sub_indptr[row_position];
    const auto in_idx = sliced_indptr[row_position] + row_offset;

    uint64_t pcg_state = static_cast<uint64_t>(labor ? indices[in_idx] : i) ^ random_seed1;
    pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    if (random_seed1 != random_seed2) {
      uint64_t pcg_state2 = static_cast<uint64_t>(labor ? indices[in_idx] : i) ^ random_seed2;
      pcg_state2 = pcg_state2 * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t xorshifted2 = static_cast<uint32_t>((pcg_state2 >> 18u) ^ pcg_state2) >> 27u;
      uint32_t rot2 = static_cast<uint32_t>(pcg_state2 >> 59u);
      uint32_t rnd2 = (xorshifted2 >> rot2) | (xorshifted2 << ((-rot2) & 31));
      pcg_state = pcg_state ^ rnd2;
    }
    uint32_t xorshifted = static_cast<uint32_t>((pcg_state >> 18u) ^ pcg_state) >> 27u;
    uint32_t rot = static_cast<uint32_t>(pcg_state >> 59u);
    uint32_t rnd_raw = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));

    const float rnd = rnd_raw * 2.3283064365386963e-10f;

    const auto prob =
        sliced_weights ? static_cast<float>(sliced_weights[i]) : 1.0f;
    const auto exp_rnd = -sycl::log(rnd);
    random_arr[i] = static_cast<float_t>(
        prob > 0 ? static_cast<float_t>(exp_rnd / static_cast<float>(prob)) : inf);
    edge_ids[i] = static_cast<edge_id_t>(row_offset);

    i += stride;
  }
}

}  // namespace ops
}  // namespace graphbolt