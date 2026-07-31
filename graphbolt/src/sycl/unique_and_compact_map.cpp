/**
 *   Copyright (c) 2024 by Contributors
 * @file sycl/unique_and_compact_map.cpp
 * @brief Unique and compact operator implementation on SYCL using hash table.
 */

#include <torch/script.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace graphbolt {
namespace ops {

constexpr int kNodeIdBits = 40;

namespace {

constexpr int BLOCK_SIZE = 512;

template <typename index_t>
class BatchLinearProbeMap {
 public:
  static constexpr int64_t EMPTY_KEY = static_cast<int64_t>(-1);
  static constexpr int64_t EMPTY_VALUE = static_cast<int64_t>(-1);

  int64_t* keys_;
  int64_t* values_;
  int64_t capacity_;

  BatchLinearProbeMap(int64_t* keys, int64_t* values, int64_t capacity)
      : keys_(keys), values_(values), capacity_(capacity) {}

  __device__ int64_t hash(int64_t key) const {
    uint64_t h = static_cast<uint64_t>(key);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return static_cast<int64_t>(h % static_cast<uint64_t>(capacity_));
  }

  __device__ int64_t* find(int64_t key) const {
    int64_t idx = hash(key);
    while (true) {
      if (keys_[idx] == key) {
        return &values_[idx];
      }
      if (keys_[idx] == EMPTY_KEY) {
        return nullptr;
      }
      idx = (idx + 1) % capacity_;
    }
  }

  __device__ void insert_and_find(int64_t key, int64_t val, int64_t** slot_out, bool* is_new_out) {
    int64_t idx = hash(key);
    while (true) {
      if (keys_[idx] == EMPTY_KEY) {
        auto key_ref = sycl::atomic_ref<
            int64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space>(keys_[idx]);
        int64_t expected = EMPTY_KEY;
        if (key_ref.compare_exchange_strong(expected, key)) {
          values_[idx] = val;
          *slot_out = &values_[idx];
          *is_new_out = true;
          return;
        }
      }
      if (keys_[idx] == key) {
        *slot_out = &values_[idx];
        *is_new_out = false;
        return;
      }
      idx = (idx + 1) % capacity_;
    }
  }
};

template <typename index_t>
__global__ void _InsertAndSetMinBatched(
    const int64_t num_edges, const int32_t* const indexes, index_t** pointers,
    const int64_t* const offsets,
    int64_t* map_keys, int64_t* map_values, int64_t capacity) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  BatchLinearProbeMap<index_t> map(map_keys, map_values, capacity);

  while (i < num_edges) {
    const auto tensor_index = indexes[i];
    const auto tensor_offset = i - offsets[tensor_index];
    const int64_t node_id = static_cast<int64_t>(pointers[tensor_index][tensor_offset]);
    const int64_t batch_index = tensor_index / 2;
    const int64_t key = node_id | (batch_index << kNodeIdBits);

    int64_t* slot = nullptr;
    bool is_new_key = false;
    map.insert_and_find(key, i, &slot, &is_new_key);

    if (!is_new_key && slot) {
      auto ref = sycl::atomic_ref<
          int64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>(*slot);
      int64_t old_val = ref.load();
      while (old_val > i && !ref.compare_exchange_strong(old_val, i)) {}
    }

    i += stride;
  }
}

template <typename index_t>
__global__ void _MapIdsBatched(
    const int num_batches, const int64_t num_edges,
    const int32_t* const indexes, index_t** pointers,
    const int64_t* const offsets, const int64_t* const unique_ids_offsets,
    const index_t* const index,
    int64_t* map_keys, int64_t* map_values, int64_t capacity,
    index_t* mapped_ids) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  BatchLinearProbeMap<index_t> map(map_keys, map_values, capacity);

  while (i < num_edges) {
    const auto tensor_index = indexes[i];
    int64_t batch_index;

    if (tensor_index >= 2 * num_batches) {
      batch_index = tensor_index - 2 * num_batches;
    } else if (tensor_index & 1) {
      batch_index = tensor_index / 2;
    } else {
      batch_index = -1;
    }

    if (batch_index >= 0) {
      const auto tensor_offset = i - offsets[tensor_index];
      const int64_t node_id = static_cast<int64_t>(pointers[tensor_index][tensor_offset]);
      const int64_t key = node_id | (batch_index << kNodeIdBits);

      auto slot = map.find(key);
      auto new_id = static_cast<index_t>(slot ? *slot : -1);
      if (index) {
        new_id = index[new_id];
      } else if (new_id >= 0) {
        new_id = static_cast<index_t>(
            static_cast<int64_t>(new_id) - unique_ids_offsets[batch_index]);
      }
      mapped_ids[i] = new_id;
    }

    i += stride;
  }
}

}  // namespace

std::vector<
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>>
UniqueAndCompactBatchedHashMapBased(
    const std::vector<torch::Tensor>& src_ids,
    const std::vector<torch::Tensor>& dst_ids,
    const std::vector<torch::Tensor>& unique_dst_ids, const int64_t rank,
    const int64_t world_size) {
  TORCH_CHECK(
      rank < world_size, "rank needs to be smaller than the world_size.");
  TORCH_CHECK(world_size <= std::numeric_limits<uint32_t>::max());
  auto scalar_type = src_ids.at(0).scalar_type();
  const auto num_batches = src_ids.size();

  constexpr int batch_id_bits = sizeof(int64_t) * 8 - 1 - kNodeIdBits;
  TORCH_CHECK(
      num_batches <= (1 << batch_id_bits),
      "UniqueAndCompactBatched supports a batch size of up to ",
      1 << batch_id_bits);

  return AT_DISPATCH_INDEX_TYPES(
      scalar_type, "unique_and_compact", ([&] {
        int64_t total_edges_2s = 0;
        int64_t total_edges_3s = 0;
        std::vector<int64_t> tensor_sizes(3 * num_batches);
        for (size_t i = 0; i < num_batches; i++) {
          tensor_sizes[2 * i] = unique_dst_ids[i].size(0);
          tensor_sizes[2 * i + 1] = src_ids[i].size(0);
          tensor_sizes[2 * num_batches + i] = dst_ids[i].size(0);
          total_edges_2s += unique_dst_ids[i].size(0) + src_ids[i].size(0);
        }
        for (size_t i = 0; i < num_batches; i++) {
          total_edges_3s += dst_ids[i].size(0);
        }

        std::vector<int64_t> offsets(3 * num_batches + 1, 0);
        for (int64_t i = 1; i <= 3 * num_batches; i++) {
          offsets[i] = offsets[i - 1] + tensor_sizes[i - 1];
        }
        int64_t total_edges = offsets[3 * num_batches];

        auto offsets_tensor = torch::from_blob(
            offsets.data(), {3 * num_batches + 1},
            torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true)).clone();
        auto offsets_dev = offsets_tensor.to(torch::Device(torch::kXPU));

        int64_t map_capacity = static_cast<int64_t>((static_cast<double>(total_edges_2s) / 0.5) * 1.1);
        if (map_capacity < 1024) map_capacity = 1024;

        auto map_keys = torch::full({map_capacity}, static_cast<int64_t>(-1),
            torch::TensorOptions().device(torch::kXPU).dtype(torch::kInt64));
        auto map_values = torch::full({map_capacity}, static_cast<int64_t>(-1),
            torch::TensorOptions().device(torch::kXPU).dtype(torch::kInt64));

        const dim3 block(BLOCK_SIZE);
        const dim3 grid(
            (total_edges_2s + BLOCK_SIZE - 1) / BLOCK_SIZE);

        auto q = c10::xpu::getCurrentXPUStream();

        std::vector<index_t*> pointer_arrays;
        for (size_t i = 0; i < num_batches; i++) {
          pointer_arrays.push_back(unique_dst_ids[i].data_ptr<index_t>());
          pointer_arrays.push_back(src_ids[i].data_ptr<index_t>());
        }
        for (size_t i = 0; i < num_batches; i++) {
          pointer_arrays.push_back(dst_ids[i].data_ptr<index_t>());
        }

        auto pointers_tensor = torch::from_blob(
            pointer_arrays.data(), {static_cast<int64_t>(pointer_arrays.size())},
            torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true)).clone();
        auto pointers_dev = pointers_tensor.to(torch::Device(torch::kXPU));

        auto indexes_cpu = std::vector<int32_t>(total_edges_2s);
        int64_t pos = 0;
        for (int32_t t = 0; t < 2 * static_cast<int32_t>(num_batches); t++) {
          for (int64_t j = 0; j < tensor_sizes[t]; j++) {
            indexes_cpu[pos++] = t;
          }
        }
        auto indexes = torch::from_blob(
            indexes_cpu.data(), {total_edges_2s},
            torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true)).clone();
        auto indexes_dev = indexes.to(torch::Device(torch::kXPU));

        q.submit([&](sycl::handler& cgh) {
          cgh.parallel_for(
              sycl::nd_range<1>(
                  sycl::range<1>(grid.x * block.x),
                  sycl::range<1>(block.x)),
              [=](sycl::nd_item<1> item) {
                _InsertAndSetMinBatched<index_t>(
                    total_edges_2s,
                    indexes_dev.data_ptr<int32_t>(),
                    reinterpret_cast<index_t**>(pointers_dev.data_ptr()),
                    offsets_dev.data_ptr<int64_t>(),
                    map_keys.data_ptr<int64_t>(),
                    map_values.data_ptr<int64_t>(),
                    map_capacity);
              });
        });

        auto unique_ids = torch::full({total_edges_2s}, static_cast<index_t>(0),
            torch::TensorOptions().device(torch::kXPU).dtype(scalar_type));

        auto unique_ids_offsets = torch::full(
            {num_batches + 1}, std::numeric_limits<int64_t>::max(),
            torch::TensorOptions().device(torch::kXPU).dtype(torch::kInt64));

        auto map_keys_cpu = map_keys.cpu();
        auto map_values_cpu = map_values.cpu();
        auto keys_ptr = map_keys_cpu.data_ptr<int64_t>();
        auto vals_ptr = map_values_cpu.data_ptr<int64_t>();

        std::vector<int64_t> local_unique_ids;
        std::vector<index_t> local_node_ids;
        std::vector<int64_t> local_batches;
        std::vector<int64_t> batch_min_unique(total_edges_2s, std::numeric_limits<int64_t>::max());

        int64_t unique_count = 0;
        for (int64_t idx = 0; idx < map_capacity; idx++) {
          if (keys_ptr[idx] != static_cast<int64_t>(-1)) {
            auto key = keys_ptr[idx];
            auto val = vals_ptr[idx];
            auto node_id = static_cast<index_t>(key & ((1LL << kNodeIdBits) - 1));
            int64_t batch_index = key >> kNodeIdBits;
            vals_ptr[idx] = unique_count;
            local_node_ids.push_back(node_id);
            local_batches.push_back(batch_index);
            if (batch_index >= 0 && static_cast<size_t>(batch_index) < batch_min_unique.size()) {
              batch_min_unique[batch_index] = std::min(batch_min_unique[batch_index], unique_count);
            }
            unique_count++;
          }
        }

        auto updated_values = torch::from_blob(
            vals_ptr, {map_capacity},
            torch::TensorOptions().dtype(torch::kInt64)).clone().to(torch::Device(torch::kXPU));

        map_values = updated_values;

        auto unique_ids_t = torch::from_blob(
            local_node_ids.data(), {unique_count},
            torch::TensorOptions().dtype(scalar_type)).clone().to(torch::Device(torch::kXPU));

        auto unique_offsets_cpu = std::vector<int64_t>(num_batches + 1);
        unique_offsets_cpu[0] = 0;
        for (int64_t b = 0; b < num_batches; b++) {
          unique_offsets_cpu[b + 1] = batch_min_unique[b];
        }
        auto unique_offsets_tensor = torch::from_blob(
            unique_offsets_cpu.data(), {num_batches + 1},
            torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true)).clone();
        auto unique_ids_offsets_dev = unique_offsets_tensor.to(torch::Device(torch::kXPU));

        auto indexes_3s_cpu = std::vector<int32_t>(total_edges_3s);
        pos = 0;
        for (int32_t t = 0; t < 3 * static_cast<int32_t>(num_batches); t++) {
          for (int64_t j = 0; j < tensor_sizes[t]; j++) {
            indexes_3s_cpu[pos++] = t;
          }
        }
        auto indexes_3s = torch::from_blob(
            indexes_3s_cpu.data(), {total_edges_3s},
            torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true)).clone();
        auto indexes_3s_dev = indexes_3s.to(torch::Device(torch::kXPU));

        auto mapped_ids = torch::empty({total_edges_3s},
            torch::TensorOptions().device(torch::kXPU).dtype(scalar_type));

        const dim3 grid_map(
            (total_edges_3s + BLOCK_SIZE - 1) / BLOCK_SIZE);

        q.submit([&](sycl::handler& cgh) {
          cgh.parallel_for(
              sycl::nd_range<1>(
                  sycl::range<1>(grid_map.x * block.x),
                  sycl::range<1>(block.x)),
              [=](sycl::nd_item<1> item) {
                _MapIdsBatched<index_t>(
                    static_cast<int>(num_batches),
                    total_edges_3s,
                    indexes_3s_dev.data_ptr<int32_t>(),
                    reinterpret_cast<index_t**>(pointers_dev.data_ptr()),
                    offsets_dev.data_ptr<int64_t>(),
                    unique_ids_offsets_dev.data_ptr<int64_t>(),
                    nullptr,
                    map_keys.data_ptr<int64_t>(),
                    map_values.data_ptr<int64_t>(),
                    map_capacity,
                    mapped_ids.data_ptr<index_t>());
              });
        });

        q.wait();

        std::vector<std::tuple<
            torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>>
            results;
        for (int64_t b = 0; b < num_batches; b++) {
          auto u_ids = unique_ids_t.slice(
              0, unique_offsets_cpu[b], unique_offsets_cpu[b + 1]);
          auto src_mapped = mapped_ids.slice(
              0, offsets[2 * b + 1], offsets[2 * b + 2]);
          auto dst_mapped = mapped_ids.slice(
              0, offsets[2 * num_batches + b], offsets[2 * num_batches + b + 1]);
          auto u_offsets = torch::from_blob(
              &unique_offsets_cpu[b], {static_cast<int64_t>(2)},
              torch::TensorOptions().dtype(torch::kInt64)).clone();
          results.emplace_back(u_ids, src_mapped, dst_mapped, u_offsets);
        }

        return results;
      }));
}

}  // namespace ops
}  // namespace graphbolt