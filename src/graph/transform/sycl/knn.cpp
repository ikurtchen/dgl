/**
 *  Copyright (c) 2024 by Contributors
 * @file graph/transform/sycl/knn.cpp
 * @brief k-nearest-neighbor (KNN) SYCL implementation.
 *        Migrated from graph/transform/cuda/knn.cu.
 *        Uses local_accessor for dynamic shared memory in
 *        BruteforceKnnShareKernel and PCG inline for random number generation.
 */

#include <dgl/array.h>
#include <dgl/random.h>
#include <dgl/runtime/device_api.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "../../../array/sycl/sycl_utils.h"
#include "../../../runtime/sycl/sycl_common.h"
#include "../knn.h"

namespace dgl {
namespace transform {
namespace impl {

// ----------- utility: Pow2Align -----------

template <typename Type>
inline std::enable_if_t<std::is_unsigned<Type>::value, Type>
Pow2Align(Type size, Type align) {
  if (align <= 1 || size <= 0) return size;
  return ((size - 1) | (align - 1)) + 1;
}

// ----------- Euclidean distance helpers -----------

template <typename FloatType, typename IdType>
inline FloatType EuclideanDist(
    const FloatType* vec1, const FloatType* vec2, const int64_t dim) {
  FloatType dist = 0;
  IdType idx = 0;
  for (; idx < dim - 3; idx += 4) {
    FloatType diff0 = vec1[idx] - vec2[idx];
    FloatType diff1 = vec1[idx + 1] - vec2[idx + 1];
    FloatType diff2 = vec1[idx + 2] - vec2[idx + 2];
    FloatType diff3 = vec1[idx + 3] - vec2[idx + 3];
    dist += diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;
  }
  for (; idx < dim; ++idx) {
    FloatType diff = vec1[idx] - vec2[idx];
    dist += diff * diff;
  }
  return dist;
}

template <typename FloatType, typename IdType>
inline FloatType EuclideanDistWithCheck(
    const FloatType* vec1, const FloatType* vec2, const int64_t dim,
    const FloatType worst_dist) {
  FloatType dist = 0;
  IdType idx = 0;
  bool early_stop = false;

  for (; idx < dim - 3; idx += 4) {
    FloatType diff0 = vec1[idx] - vec2[idx];
    FloatType diff1 = vec1[idx + 1] - vec2[idx + 1];
    FloatType diff2 = vec1[idx + 2] - vec2[idx + 2];
    FloatType diff3 = vec1[idx + 3] - vec2[idx + 3];
    dist += diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;
    if (dist > worst_dist) {
      early_stop = true;
      idx = dim;
      break;
    }
  }
  for (; idx < dim; ++idx) {
    FloatType diff = vec1[idx] - vec2[idx];
    dist += diff * diff;
    if (dist > worst_dist) {
      early_stop = true;
      break;
    }
  }
  if (early_stop) {
    return std::numeric_limits<FloatType>::max();
  } else {
    return dist;
  }
}

// ----------- Heap operations (device functions) -----------

template <typename FloatType, typename IdType>
inline void BuildHeap(IdType* indices, FloatType* dists, int size) {
  for (int i = size / 2 - 1; i >= 0; --i) {
    IdType idx = i;
    while (true) {
      IdType largest = idx;
      IdType left = idx * 2 + 1;
      IdType right = left + 1;
      if (left < size && dists[left] > dists[largest]) {
        largest = left;
      }
      if (right < size && dists[right] > dists[largest]) {
        largest = right;
      }
      if (largest != idx) {
        IdType tmp_idx = indices[largest];
        indices[largest] = indices[idx];
        indices[idx] = tmp_idx;

        FloatType tmp_dist = dists[largest];
        dists[largest] = dists[idx];
        dists[idx] = tmp_dist;
        idx = largest;
      } else {
        break;
      }
    }
  }
}

template <typename FloatType, typename IdType>
inline void HeapInsert(
    IdType* indices, FloatType* dist, IdType new_idx, FloatType new_dist,
    int size, bool check_repeat = false) {
  if (new_dist > dist[0]) return;

  if (check_repeat) {
    for (IdType i = 0; i < size; ++i) {
      if (indices[i] == new_idx) return;
    }
  }

  IdType left = 0, right = 0, idx = 0, largest = 0;
  dist[0] = new_dist;
  indices[0] = new_idx;
  while (true) {
    left = idx * 2 + 1;
    right = left + 1;
    if (left < size && dist[left] > dist[largest]) {
      largest = left;
    }
    if (right < size && dist[right] > dist[largest]) {
      largest = right;
    }
    if (largest != idx) {
      IdType tmp_idx = indices[idx];
      indices[idx] = indices[largest];
      indices[largest] = tmp_idx;

      FloatType tmp_dist = dist[idx];
      dist[idx] = dist[largest];
      dist[largest] = tmp_dist;

      idx = largest;
    } else {
      break;
    }
  }
}

template <typename FloatType, typename IdType>
inline bool FlaggedHeapInsert(
    IdType* indices, FloatType* dist, bool* flags, IdType new_idx,
    FloatType new_dist, bool new_flag, int size, bool check_repeat = false) {
  if (new_dist > dist[0]) return false;

  if (check_repeat) {
    for (IdType i = 0; i < size; ++i) {
      if (indices[i] == new_idx) return false;
    }
  }

  IdType left = 0, right = 0, idx = 0, largest = 0;
  dist[0] = new_dist;
  indices[0] = new_idx;
  flags[0] = new_flag;
  while (true) {
    left = idx * 2 + 1;
    right = left + 1;
    if (left < size && dist[left] > dist[largest]) {
      largest = left;
    }
    if (right < size && dist[right] > dist[largest]) {
      largest = right;
    }
    if (largest != idx) {
      IdType tmp_idx = indices[idx];
      indices[idx] = indices[largest];
      indices[largest] = tmp_idx;

      FloatType tmp_dist = dist[idx];
      dist[idx] = dist[largest];
      dist[largest] = tmp_dist;

      bool tmp_flag = flags[idx];
      flags[idx] = flags[largest];
      flags[largest] = tmp_flag;

      idx = largest;
    } else {
      break;
    }
  }
  return true;
}

// ----------- kernel: BruteforceKnnKernel -----------

template <typename FloatType, typename IdType>
void BruteforceKnnKernel(
    const FloatType* data_points, const IdType* data_offsets,
    const FloatType* query_points, const IdType* query_offsets, const int k,
    FloatType* dists, IdType* query_out, IdType* data_out,
    const int64_t num_batches, const int64_t feature_size,
    sycl::nd_item<1> item) {
  const IdType q_idx = item.get_group(0) * item.get_local_range(0) +
                       item.get_local_id(0);
  if (q_idx >= query_offsets[num_batches]) return;
  IdType batch_idx = 0;
  for (IdType b = 0; b < num_batches + 1; ++b) {
    if (query_offsets[b] > q_idx) {
      batch_idx = b - 1;
      break;
    }
  }
  const IdType data_start = data_offsets[batch_idx],
               data_end = data_offsets[batch_idx + 1];

  for (IdType k_idx = 0; k_idx < k; ++k_idx) {
    query_out[q_idx * k + k_idx] = q_idx;
    dists[q_idx * k + k_idx] = std::numeric_limits<FloatType>::max();
  }
  FloatType worst_dist = std::numeric_limits<FloatType>::max();

  for (IdType d_idx = data_start; d_idx < data_end; ++d_idx) {
    FloatType tmp_dist = EuclideanDistWithCheck<FloatType, IdType>(
        query_points + q_idx * feature_size,
        data_points + d_idx * feature_size, feature_size, worst_dist);

    IdType out_offset = q_idx * k;
    HeapInsert<FloatType, IdType>(
        data_out + out_offset, dists + out_offset, d_idx, tmp_dist, k);
    worst_dist = dists[q_idx * k];
  }
}

// ----------- kernel: BruteforceKnnShareKernel -----------
// Uses sycl::local_accessor for dynamic shared memory,
// replacing CUDA's "extern __shared__" with local_accessor
// allocated to the needed byte size.

template <typename FloatType, typename IdType>
void BruteforceKnnShareKernel(
    const FloatType* data_points, const IdType* data_offsets,
    const FloatType* query_points, const IdType* query_offsets,
    const IdType* block_batch_id, const IdType* local_block_id, const int k,
    FloatType* dists, IdType* query_out, IdType* data_out,
    const int64_t num_batches, const int64_t feature_size,
    sycl::nd_item<1> item) {
  const IdType block_idx = static_cast<IdType>(item.get_group(0));
  const IdType block_size = static_cast<IdType>(item.get_local_range(0));
  const IdType batch_idx = block_batch_id[block_idx];
  const IdType local_bid = local_block_id[block_idx];
  const IdType query_start =
      query_offsets[batch_idx] + block_size * local_bid;
  const IdType query_end =
      sycl::min(query_start + block_size, query_offsets[batch_idx + 1]);
  if (query_start >= query_end) return;
  const IdType query_idx = query_start + item.get_local_id(0);
  const IdType data_start = data_offsets[batch_idx];
  const IdType data_end = data_offsets[batch_idx + 1];

  // Dynamic shared memory layout: data_buff + query_buff + dist_buff + res_buff
  // data_buff:    block_size * feature_size * sizeof(FloatType)
  // query_buff:   block_size * feature_size * sizeof(FloatType)
  // dist_buff:    block_size * k * sizeof(FloatType)
  // res_buff:     block_size * k * sizeof(IdType)
  constexpr size_t smem_align = std::max(sizeof(IdType), sizeof(FloatType));
  const size_t single_shared_mem = Pow2Align<size_t>(
      (k + 2 * feature_size) * sizeof(FloatType) + k * sizeof(IdType),
      smem_align);
  const size_t smem_total = single_shared_mem * block_size;
  const size_t elem_count = smem_total / sizeof(FloatType);

  sycl::local_accessor<FloatType, 1> smem(
      sycl::range<1>(elem_count), item);
  FloatType* data_buff = smem.get_pointer();
  FloatType* query_buff = data_buff + block_size * feature_size;
  FloatType* dist_buff = query_buff + block_size * feature_size;
  IdType* res_buff = reinterpret_cast<IdType*>(
      Pow2Align<uint64_t>(
          reinterpret_cast<uint64_t>(dist_buff + block_size * k),
          sizeof(IdType)));

  FloatType worst_dist = std::numeric_limits<FloatType>::max();

  // Initialize dist buffer with infinity
  for (auto i = 0; i < k; ++i) {
    dist_buff[item.get_local_id(0) + i * block_size] =
        std::numeric_limits<FloatType>::max();
  }

  // Load query data to shared memory (transposed layout to avoid bank
  // conflicts)
  if (query_idx < query_end) {
    for (auto i = 0; i < feature_size; ++i) {
      query_buff[item.get_local_id(0) + i * block_size] =
          query_points[query_idx * feature_size + i];
    }
  }

  // Iterate over data tiles
  for (auto tile_start = data_start; tile_start < data_end;
       tile_start += block_size) {
    IdType load_idx = tile_start + item.get_local_id(0);
    if (load_idx < data_end) {
      for (auto i = 0; i < feature_size; ++i) {
        data_buff[item.get_local_id(0) * feature_size + i] =
            data_points[load_idx * feature_size + i];
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    IdType true_block_size =
        sycl::min(data_end - tile_start, block_size);
    if (query_idx < query_end) {
      for (IdType d_idx = 0; d_idx < true_block_size; ++d_idx) {
        FloatType tmp_dist = 0;
        bool early_stop = false;
        IdType dim_idx = 0;

        for (; dim_idx < feature_size - 3; dim_idx += 4) {
          FloatType diff0 =
              query_buff[item.get_local_id(0) + block_size * (dim_idx)] -
              data_buff[d_idx * feature_size + dim_idx];
          FloatType diff1 =
              query_buff[item.get_local_id(0) + block_size * (dim_idx + 1)] -
              data_buff[d_idx * feature_size + dim_idx + 1];
          FloatType diff2 =
              query_buff[item.get_local_id(0) + block_size * (dim_idx + 2)] -
              data_buff[d_idx * feature_size + dim_idx + 2];
          FloatType diff3 =
              query_buff[item.get_local_id(0) + block_size * (dim_idx + 3)] -
              data_buff[d_idx * feature_size + dim_idx + 3];

          tmp_dist +=
              diff0 * diff0 + diff1 * diff1 + diff2 * diff2 + diff3 * diff3;

          if (tmp_dist > worst_dist) {
            early_stop = true;
            dim_idx = feature_size;
            break;
          }
        }

        for (; dim_idx < feature_size; ++dim_idx) {
          const FloatType diff =
              query_buff[item.get_local_id(0) + dim_idx * block_size] -
              data_buff[d_idx * feature_size + dim_idx];
          tmp_dist += diff * diff;

          if (tmp_dist > worst_dist) {
            early_stop = true;
            break;
          }
        }

        if (early_stop) continue;

        HeapInsert<FloatType, IdType>(
            res_buff + item.get_local_id(0) * k,
            dist_buff + item.get_local_id(0) * k, d_idx + tile_start,
            tmp_dist, k);
        worst_dist = dist_buff[item.get_local_id(0) * k];
      }
    }
    item.barrier(sycl::access::fence_space::local_space);
  }

  // Copy result to global memory
  if (query_idx < query_end) {
    for (auto i = 0; i < k; ++i) {
      dists[query_idx * k + i] = dist_buff[item.get_local_id(0) * k + i];
      data_out[query_idx * k + i] = res_buff[item.get_local_id(0) * k + i];
      query_out[query_idx * k + i] = query_idx;
    }
  }
}

// ----------- kernel: GetNumBlockPerSegment -----------

template <typename IdType>
void GetNumBlockPerSegment(
    const IdType* offsets, IdType* out, const int64_t batch_size,
    const int64_t block_size, sycl::nd_item<1> item) {
  const IdType idx = item.get_group(0) * item.get_local_range(0) +
                     item.get_local_id(0);
  if (idx < batch_size) {
    out[idx] = (offsets[idx + 1] - offsets[idx] - 1) / block_size + 1;
  }
}

// ----------- kernel: GetBlockInfo -----------

template <typename IdType>
void GetBlockInfo(
    const IdType* num_block_prefixsum, IdType* block_batch_id,
    IdType* local_block_id, size_t batch_size, size_t num_blocks,
    sycl::nd_item<1> item) {
  const IdType idx = item.get_group(0) * item.get_local_range(0) +
                     item.get_local_id(0);
  IdType i = 0;

  if (idx < num_blocks) {
    for (; i < batch_size; ++i) {
      if (num_block_prefixsum[i] > idx) break;
    }
    i--;
    block_batch_id[idx] = i;
    local_block_id[idx] = idx - num_block_prefixsum[i];
  }
}

// ----------- kernel: SetupRngKernel -----------

void SetupRngKernel(
    uint64_t* states, const uint64_t seed, const size_t n,
    sycl::nd_item<1> item) {
  size_t id = item.get_group(0) * item.get_local_range(0) +
              item.get_local_id(0);
  if (id < n) {
    // For PCG, the state is (state, inc). We store seed+id as initial state.
    states[id * 2] = seed + id;
    states[id * 2 + 1] = 1442695040888963407ULL;
  }
}

// ----------- kernel: RandomInitNeighborsKernel -----------

template <typename FloatType, typename IdType>
void RandomInitNeighborsKernel(
    const FloatType* points, const IdType* offsets, IdType* central_nodes,
    IdType* neighbors, FloatType* dists, bool* flags, const int k,
    const int64_t feature_size, const int64_t batch_size, const uint64_t seed,
    sycl::nd_item<1> item) {
  const IdType point_idx = item.get_group(0) * item.get_local_range(0) +
                           item.get_local_id(0);
  IdType batch_idx = 0;
  if (point_idx >= offsets[batch_size]) return;

  // PCG RNG state per work-item
  uint64_t pcg_state = seed + point_idx;

  // Find the segment location in the input batch
  for (IdType b = 0; b < batch_size + 1; ++b) {
    if (offsets[b] > point_idx) {
      batch_idx = b - 1;
      break;
    }
  }

  const IdType segment_size = offsets[batch_idx + 1] - offsets[batch_idx];
  IdType* current_neighbors = neighbors + point_idx * k;
  IdType* current_central_nodes = central_nodes + point_idx * k;
  bool* current_flags = flags + point_idx * k;
  FloatType* current_dists = dists + point_idx * k;
  IdType segment_start = offsets[batch_idx];

  // Reservoir sampling for the first k elements
  for (IdType i = 0; i < k; ++i) {
    current_neighbors[i] = i + segment_start;
    current_central_nodes[i] = point_idx;
  }
  for (IdType i = k; i < segment_size; ++i) {
    // PCG random
    pcg_state =
        pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
    uint32_t rot = pcg_state >> 59u;
    uint32_t rnd =
        (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    const IdType j = static_cast<IdType>(rnd % (i + 1));
    if (j < k) current_neighbors[j] = i + segment_start;
  }

  // Compute distances and set flags
  for (IdType i = 0; i < k; ++i) {
    current_flags[i] = true;
    current_dists[i] = EuclideanDist<FloatType, IdType>(
        points + point_idx * feature_size,
        points + current_neighbors[i] * feature_size, feature_size);
  }

  // Build max-heap
  BuildHeap<FloatType, IdType>(neighbors + point_idx * k, current_dists, k);
}

// ----------- kernel: FindCandidatesKernel -----------

template <typename IdType>
void FindCandidatesKernel(
    const IdType* offsets, IdType* new_candidates, IdType* old_candidates,
    IdType* neighbors, bool* flags, const uint64_t seed,
    const int64_t batch_size, const int num_candidates, const int k,
    sycl::nd_item<1> item) {
  const IdType point_idx = item.get_group(0) * item.get_local_range(0) +
                           item.get_local_id(0);
  IdType batch_idx = 0;
  if (point_idx >= offsets[batch_size]) return;

  // PCG RNG state per work-item
  uint64_t pcg_state = seed + point_idx;

  // Find the segment location
  for (IdType b = 0; b < batch_size + 1; ++b) {
    if (offsets[b] > point_idx) {
      batch_idx = b - 1;
      break;
    }
  }

  IdType segment_start = offsets[batch_idx],
         segment_end = offsets[batch_idx + 1];
  IdType* current_neighbors = neighbors + point_idx * k;
  bool* current_flags = flags + point_idx * k;

  // Reset candidates (candidate[0] stores length)
  IdType* new_candidates_ptr =
      new_candidates + point_idx * (num_candidates + 1);
  IdType* old_candidates_ptr =
      old_candidates + point_idx * (num_candidates + 1);
  new_candidates_ptr[0] = 0;
  old_candidates_ptr[0] = 0;

  // Select candidates from current knn graph (reservoir sampling via
  // candidate[0])
  for (IdType i = 0; i < k; ++i) {
    IdType candidate = current_neighbors[i];
    IdType* candidate_array =
        current_flags[i] ? new_candidates_ptr : old_candidates_ptr;
    IdType curr_num = candidate_array[0];
    IdType* candidate_data = candidate_array + 1;

    if (curr_num < num_candidates) {
      candidate_data[curr_num] = candidate;
    } else {
      pcg_state =
          pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      uint32_t rot = pcg_state >> 59u;
      uint32_t rnd =
          (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
      IdType pos = static_cast<IdType>(rnd % (curr_num + 1));
      if (pos < num_candidates) candidate_data[pos] = candidate;
    }
    ++candidate_array[0];
  }

  // Select candidates from reverse knn graph
  IdType index_start = segment_start * k, index_end = segment_end * k;
  for (IdType i = index_start; i < index_end; ++i) {
    if (neighbors[i] == point_idx) {
      IdType reverse_candidate =
          (i - index_start) / k + segment_start;
      IdType* candidate_array =
          flags[i] ? new_candidates_ptr : old_candidates_ptr;
      IdType curr_num = candidate_array[0];
      IdType* candidate_data = candidate_array + 1;

      if (curr_num < num_candidates) {
        candidate_data[curr_num] = reverse_candidate;
      } else {
        pcg_state =
            pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd =
            (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        IdType pos = static_cast<IdType>(rnd % (curr_num + 1));
        if (pos < num_candidates) candidate_data[pos] = reverse_candidate;
      }
      ++candidate_array[0];
    }
  }

  // Clamp candidate counts
  if (new_candidates_ptr[0] > num_candidates)
    new_candidates_ptr[0] = num_candidates;
  if (old_candidates_ptr[0] > num_candidates)
    old_candidates_ptr[0] = num_candidates;

  // Mark new_candidates as old
  IdType num_new_candidates = new_candidates_ptr[0];
  for (IdType i = 0; i < k; ++i) {
    IdType neighbor_idx = current_neighbors[i];
    if (current_flags[i]) {
      for (IdType j = 1; j < num_new_candidates + 1; ++j) {
        if (new_candidates_ptr[j] == neighbor_idx) {
          current_flags[i] = false;
          break;
        }
      }
    }
  }
}

// ----------- kernel: UpdateNeighborsKernel -----------

template <typename FloatType, typename IdType>
void UpdateNeighborsKernel(
    const FloatType* points, const IdType* offsets, IdType* neighbors,
    IdType* new_candidates, IdType* old_candidates, FloatType* distances,
    bool* flags, IdType* num_updates, const int64_t batch_size,
    const int num_candidates, const int k, const int64_t feature_size,
    sycl::nd_item<1> item) {
  const IdType point_idx = item.get_group(0) * item.get_local_range(0) +
                           item.get_local_id(0);
  if (point_idx >= offsets[batch_size]) return;
  IdType* current_neighbors = neighbors + point_idx * k;
  bool* current_flags = flags + point_idx * k;
  FloatType* current_dists = distances + point_idx * k;
  IdType* new_candidates_ptr =
      new_candidates + point_idx * (num_candidates + 1);
  IdType* old_candidates_ptr =
      old_candidates + point_idx * (num_candidates + 1);
  IdType num_new_candidates = new_candidates_ptr[0];
  IdType num_old_candidates = old_candidates_ptr[0];
  IdType current_num_updates = 0;

  // Process new candidates
  for (IdType i = 1; i <= num_new_candidates; ++i) {
    IdType new_c = new_candidates_ptr[i];

    // Two-hop new/old candidates of the current new candidate
    IdType* twohop_new_ptr =
        new_candidates + new_c * (num_candidates + 1);
    IdType* twohop_old_ptr =
        old_candidates + new_c * (num_candidates + 1);
    IdType num_twohop_new = twohop_new_ptr[0];
    IdType num_twohop_old = twohop_old_ptr[0];
    FloatType worst_dist = current_dists[0];

    // new - new
    for (IdType j = 1; j <= num_twohop_new; ++j) {
      IdType twohop_new_c = twohop_new_ptr[j];
      FloatType new_dist = EuclideanDistWithCheck<FloatType, IdType>(
          points + point_idx * feature_size,
          points + twohop_new_c * feature_size, feature_size, worst_dist);

      if (FlaggedHeapInsert<FloatType, IdType>(
              current_neighbors, current_dists, current_flags, twohop_new_c,
              new_dist, true, k, true)) {
        ++current_num_updates;
        worst_dist = current_dists[0];
      }
    }

    // new - old
    for (IdType j = 1; j <= num_twohop_old; ++j) {
      IdType twohop_old_c = twohop_old_ptr[j];
      FloatType new_dist = EuclideanDistWithCheck<FloatType, IdType>(
          points + point_idx * feature_size,
          points + twohop_old_c * feature_size, feature_size, worst_dist);

      if (FlaggedHeapInsert<FloatType, IdType>(
              current_neighbors, current_dists, current_flags, twohop_old_c,
              new_dist, true, k, true)) {
        ++current_num_updates;
        worst_dist = current_dists[0];
      }
    }
  }

  // Process old candidates
  for (IdType i = 1; i <= num_old_candidates; ++i) {
    IdType old_c = old_candidates_ptr[i];

    // New candidates of the current old candidate
    IdType* twohop_new_ptr =
        new_candidates + old_c * (num_candidates + 1);
    IdType num_twohop_new = twohop_new_ptr[0];
    FloatType worst_dist = current_dists[0];

    // old - new
    for (IdType j = 1; j <= num_twohop_new; ++j) {
      IdType twohop_new_c = twohop_new_ptr[j];
      FloatType new_dist = EuclideanDistWithCheck<FloatType, IdType>(
          points + point_idx * feature_size,
          points + twohop_new_c * feature_size, feature_size, worst_dist);

      if (FlaggedHeapInsert<FloatType, IdType>(
              current_neighbors, current_dists, current_flags, twohop_new_c,
              new_dist, true, k, true)) {
        ++current_num_updates;
        worst_dist = current_dists[0];
      }
    }
  }

  num_updates[point_idx] = current_num_updates;
}

}  // namespace impl

// ----------- host launcher: KNN -----------

template <DGLDeviceType XPU, typename FloatType, typename IdType>
void KNN(
    const NDArray& data_points, const IdArray& data_offsets,
    const NDArray& query_points, const IdArray& query_offsets, const int k,
    IdArray result, const std::string& algorithm) {
  const auto& ctx = data_points->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();
  const int64_t batch_size = data_offsets->shape[0] - 1;
  const int64_t feature_size = data_points->shape[1];
  const IdType* data_offsets_data = data_offsets.Ptr<IdType>();
  const IdType* query_offsets_data = query_offsets.Ptr<IdType>();
  const FloatType* data_points_data = data_points.Ptr<FloatType>();
  const FloatType* query_points_data = query_points.Ptr<FloatType>();
  IdType* query_out = result.Ptr<IdType>();
  IdType* data_out = query_out + k * query_points->shape[0];

  if (algorithm == std::string("bruteforce")) {
    FloatType* dists = static_cast<FloatType*>(device->AllocWorkspace(
        ctx, k * query_points->shape[0] * sizeof(FloatType)));

    const int64_t block_size =
        dgl::sycl::FindNumThreads(query_points->shape[0]);
    const int64_t num_blocks =
        (query_points->shape[0] - 1) / block_size + 1;

    SYCL_KERNEL_CALL(
        impl::BruteforceKnnKernel, num_blocks, block_size, 0, queue,
        data_points_data, data_offsets_data, query_points_data,
        query_offsets_data, k, dists, query_out, data_out, batch_size,
        feature_size, item);

    device->FreeWorkspace(ctx, dists);

  } else if (algorithm == std::string("bruteforce-sharemem")) {
    constexpr size_t smem_align =
        std::max(sizeof(IdType), sizeof(FloatType));
    const int64_t block_size = 128;  // Fixed block size for shared-memory KNN

    const int64_t single_shared_mem = static_cast<int64_t>(
        impl::Pow2Align<size_t>(
            (k + 2 * feature_size) * sizeof(FloatType) + k * sizeof(IdType),
            smem_align));

    // Determine the number of blocks per segment
    IdType* num_block_per_segment = static_cast<IdType*>(
        device->AllocWorkspace(ctx, batch_size * sizeof(IdType)));
    IdType* num_block_prefixsum = static_cast<IdType*>(
        device->AllocWorkspace(ctx, batch_size * sizeof(IdType)));

    int64_t temp_block_size =
        dgl::sycl::FindNumThreads(batch_size);
    int64_t temp_num_blocks = (batch_size - 1) / temp_block_size + 1;
    SYCL_KERNEL_CALL(
        impl::GetNumBlockPerSegment, temp_num_blocks, temp_block_size, 0,
        queue, query_offsets_data, num_block_per_segment, batch_size,
        block_size, item);

    // Host-side exclusive scan
    queue.wait();
    std::vector<IdType> host_nbps(batch_size);
    device->CopyDataFromTo(
        num_block_per_segment, 0, host_nbps.data(), 0,
        batch_size * sizeof(IdType), ctx, DGLContext{kDGLCPU, 0},
        DGLDataTypeTraits<IdType>::dtype);
    device->StreamSync(ctx, queue);

    IdType running = 0;
    for (int64_t i = 0; i < batch_size; ++i) {
      IdType val = host_nbps[i];
      host_nbps[i] = running;
      running += val;
    }

    device->CopyDataFromTo(
        host_nbps.data(), 0, num_block_prefixsum, 0,
        batch_size * sizeof(IdType), DGLContext{kDGLCPU, 0}, ctx,
        DGLDataTypeTraits<IdType>::dtype);

    int64_t num_blocks = running + host_nbps[batch_size - 1];
    device->FreeWorkspace(ctx, num_block_per_segment);

    // Get batch id and local id
    temp_block_size = dgl::sycl::FindNumThreads(num_blocks);
    temp_num_blocks = (num_blocks - 1) / temp_block_size + 1;
    IdType* block_batch_id = static_cast<IdType*>(
        device->AllocWorkspace(ctx, num_blocks * sizeof(IdType)));
    IdType* local_block_id = static_cast<IdType*>(
        device->AllocWorkspace(ctx, num_blocks * sizeof(IdType)));

    SYCL_KERNEL_CALL(
        impl::GetBlockInfo, temp_num_blocks, temp_block_size, 0, queue,
        num_block_prefixsum, block_batch_id, local_block_id, batch_size,
        num_blocks, item);

    FloatType* dists = static_cast<FloatType*>(device->AllocWorkspace(
        ctx, k * query_points->shape[0] * sizeof(FloatType)));

    SYCL_KERNEL_CALL(
        impl::BruteforceKnnShareKernel, num_blocks, block_size,
        single_shared_mem * block_size, queue, data_points_data,
        data_offsets_data, query_points_data, query_offsets_data,
        block_batch_id, local_block_id, k, dists, query_out, data_out,
        batch_size, feature_size, item);

    device->FreeWorkspace(ctx, num_block_prefixsum);
    device->FreeWorkspace(ctx, dists);
    device->FreeWorkspace(ctx, local_block_id);
    device->FreeWorkspace(ctx, block_batch_id);
  } else {
    LOG(FATAL) << "Algorithm " << algorithm << " is not supported on SYCL.";
  }
}

// ----------- host launcher: NNDescent -----------

template <DGLDeviceType XPU, typename FloatType, typename IdType>
void NNDescent(
    const NDArray& points, const IdArray& offsets, IdArray result, const int k,
    const int num_iters, const int num_candidates, const double delta) {
  const auto& ctx = points->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();
  const int64_t num_nodes = points->shape[0];
  const int64_t feature_size = points->shape[1];
  const int64_t batch_size = offsets->shape[0] - 1;
  const IdType* offsets_data = offsets.Ptr<IdType>();
  const FloatType* points_data = points.Ptr<FloatType>();

  IdType* central_nodes = result.Ptr<IdType>();
  IdType* neighbors = central_nodes + k * num_nodes;
  uint64_t seed;

  // Use work-group size = warp size for simple kernels
  int64_t block_size = 32;
  int64_t num_blocks = (num_nodes - 1) / block_size + 1;

  // Allocate workspace
  IdType* new_candidates = static_cast<IdType*>(device->AllocWorkspace(
      ctx, num_nodes * (num_candidates + 1) * sizeof(IdType)));
  IdType* old_candidates = static_cast<IdType*>(device->AllocWorkspace(
      ctx, num_nodes * (num_candidates + 1) * sizeof(IdType)));
  IdType* num_updates = static_cast<IdType*>(
      device->AllocWorkspace(ctx, num_nodes * sizeof(IdType)));
  FloatType* distances = static_cast<FloatType*>(
      device->AllocWorkspace(ctx, num_nodes * k * sizeof(FloatType)));
  bool* flags = static_cast<bool*>(
      device->AllocWorkspace(ctx, num_nodes * k * sizeof(bool)));

  IdType* total_num_updates_d = static_cast<IdType*>(
      device->AllocWorkspace(ctx, sizeof(IdType)));

  // Random initialize neighbors
  seed = RandomEngine::ThreadLocal()->RandInt<uint64_t>(
      std::numeric_limits<uint64_t>::max());
  SYCL_KERNEL_CALL(
      impl::RandomInitNeighborsKernel, num_blocks, block_size, 0, queue,
      points_data, offsets_data, central_nodes, neighbors, distances, flags, k,
      feature_size, batch_size, seed, item);

  IdType total_num_updates = 0;
  for (int i = 0; i < num_iters; ++i) {
    // Select candidates
    seed = RandomEngine::ThreadLocal()->RandInt<uint64_t>(
        std::numeric_limits<uint64_t>::max());
    SYCL_KERNEL_CALL(
        impl::FindCandidatesKernel, num_blocks, block_size, 0, queue,
        offsets_data, new_candidates, old_candidates, neighbors, flags, seed,
        batch_size, num_candidates, k, item);

    // Update
    SYCL_KERNEL_CALL(
        impl::UpdateNeighborsKernel, num_blocks, block_size, 0, queue,
        points_data, offsets_data, neighbors, new_candidates, old_candidates,
        distances, flags, num_updates, batch_size, num_candidates, k,
        feature_size, item);

    // Sum updates on host
    queue.wait();
    total_num_updates = 0;
    std::vector<IdType> host_updates(num_nodes);
    device->CopyDataFromTo(
        num_updates, 0, host_updates.data(), 0,
        num_nodes * sizeof(IdType), ctx, DGLContext{kDGLCPU, 0},
        DGLDataTypeTraits<IdType>::dtype);
    device->StreamSync(ctx, queue);
    for (IdType j = 0; j < num_nodes; ++j) {
      total_num_updates += host_updates[j];
    }
    device->CopyDataFromTo(
        &total_num_updates, 0, total_num_updates_d, 0, sizeof(IdType),
        DGLContext{kDGLCPU, 0}, ctx, DGLDataTypeTraits<IdType>::dtype);

    if (total_num_updates <=
        static_cast<IdType>(delta * k * num_nodes)) {
      break;
    }
  }

  device->FreeWorkspace(ctx, new_candidates);
  device->FreeWorkspace(ctx, old_candidates);
  device->FreeWorkspace(ctx, num_updates);
  device->FreeWorkspace(ctx, distances);
  device->FreeWorkspace(ctx, flags);
  device->FreeWorkspace(ctx, total_num_updates_d);
}

// ----------- explicit instantiations -----------

template void KNN<kDGLSYCL, float, int32_t>(
    const NDArray&, const IdArray&, const NDArray&, const IdArray&, int,
    IdArray, const std::string&);
template void KNN<kDGLSYCL, float, int64_t>(
    const NDArray&, const IdArray&, const NDArray&, const IdArray&, int,
    IdArray, const std::string&);
template void KNN<kDGLSYCL, double, int32_t>(
    const NDArray&, const IdArray&, const NDArray&, const IdArray&, int,
    IdArray, const std::string&);
template void KNN<kDGLSYCL, double, int64_t>(
    const NDArray&, const IdArray&, const NDArray&, const IdArray&, int,
    IdArray, const std::string&);

template void NNDescent<kDGLSYCL, float, int32_t>(
    const NDArray&, const IdArray&, IdArray, int, int, int, double);
template void NNDescent<kDGLSYCL, float, int64_t>(
    const NDArray&, const IdArray&, IdArray, int, int, int, double);
template void NNDescent<kDGLSYCL, double, int32_t>(
    const NDArray&, const IdArray&, IdArray, int, int, int, double);
template void NNDescent<kDGLSYCL, double, int64_t>(
    const NDArray&, const IdArray&, IdArray, int, int, int, double);

}  // namespace transform
}  // namespace dgl