/**
 *   Copyright (c) 2024 by Contributors
 * @file sycl/gpu_graph_cache.cpp
 * @brief GPU graph cache implementation on SYCL.
 */

#include <graphbolt/async.h>
#include <torch/custom_class.h>
#include <torch/torch.h>

#include <cstddef>
#include <limits>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <vector>

namespace graphbolt {
namespace sycl {

namespace {

constexpr int kIntBlockSize = 512;

template <typename index_t>
class SimpleLinearProbeMap {
 public:
  static constexpr index_t EMPTY_KEY = static_cast<index_t>(-1);
  static constexpr index_t EMPTY_VALUE = std::numeric_limits<index_t>::lowest();

  index_t* keys_;
  index_t* values_;
  int64_t capacity_;

  SimpleLinearProbeMap(index_t* keys, index_t* values, int64_t capacity)
      : keys_(keys), values_(values), capacity_(capacity) {}

  __device__ index_t hash(index_t key) const {
    uint64_t h = static_cast<uint64_t>(key);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return static_cast<index_t>(h % static_cast<uint64_t>(capacity_));
  }

  __device__ index_t* find(index_t key) const {
    index_t idx = hash(key);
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

  __device__ bool insert_and_find(index_t key, index_t val, index_t** slot_out, bool* is_new_out) {
    index_t idx = hash(key);
    while (true) {
      if (keys_[idx] == EMPTY_KEY) {
        auto key_ref = sycl::atomic_ref<
            index_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space>(keys_[idx]);
        index_t expected = EMPTY_KEY;
        if (key_ref.compare_exchange_strong(expected, key)) {
          values_[idx] = val;
          *slot_out = &values_[idx];
          *is_new_out = true;
          return true;
        }
      }
      if (keys_[idx] == key) {
        *slot_out = &values_[idx];
        *is_new_out = false;
        return false;
      }
      idx = (idx + 1) % capacity_;
    }
  }
};

template <typename index_t>
__global__ void _Insert(
    const int64_t num_nodes, const index_t num_existing, const index_t* seeds,
    const index_t* missing_indices, const index_t* indices,
    index_t* map_keys, index_t* map_values, int64_t capacity) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  SimpleLinearProbeMap<index_t> map(map_keys, map_values, capacity);

  while (i < num_nodes) {
    const auto key = seeds[missing_indices[indices[i]]];

    auto slot = map.find(key);
    if (slot) {
      *slot = num_existing + static_cast<index_t>(i);
    }

    i += stride;
  }
}

template <typename index_t>
__global__ void _QueryAndIncrement(
    const int64_t num_nodes, const index_t* seeds, index_t* positions,
    index_t* map_keys, index_t* map_values, int64_t capacity) {
  int64_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;

  SimpleLinearProbeMap<index_t> map(map_keys, map_values, capacity);
  constexpr index_t minusONE = static_cast<index_t>(-1);

  while (i < num_nodes) {
    const auto key = seeds[i];

    index_t* slot = nullptr;
    bool is_new_key = false;
    map.insert_and_find(key, minusONE, &slot, &is_new_key);

    int64_t position = -1;

    if (!is_new_key && slot) {
      auto ref = sycl::atomic_ref<
          index_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>(*slot);
      position = static_cast<int64_t>(ref.load());
      if (position < 0) {
        position = static_cast<int64_t>(ref.fetch_add(-1)) - 1;
      }
    }

    positions[i] = static_cast<index_t>(position);

    i += stride;
  }
}

class GpuGraphCache : public torch::CustomClassHolder {
  static constexpr double kDoubleLoadFactor = 0.8;
  static constexpr int kIntGrowthFactor = 2;

 public:
  GpuGraphCache(
      const int64_t num_edges, const int64_t threshold,
      torch::ScalarType indptr_dtype, std::vector<torch::ScalarType> dtypes,
      bool has_original_edge_ids) {
    threshold_ = threshold;
    map_size_ = 0;
    num_nodes_ = 0;
    num_edges_ = 0;

    const int64_t initial_node_capacity = 1024;
    const int64_t initial_map_capacity = static_cast<int64_t>(initial_node_capacity / kDoubleLoadFactor);

    map_capacity_ = initial_map_capacity;
    map_keys_ = torch::empty(
        map_capacity_, torch::TensorOptions().device(torch::kXPU).dtype(dtypes[0]));
    map_values_ = torch::empty(
        map_capacity_, torch::TensorOptions().device(torch::kXPU).dtype(dtypes[0]));

    auto keys_ptr = map_keys_.data_ptr<int64_t>();
    auto values_ptr = map_values_.data_ptr<int64_t>();
    auto q = c10::xpu::getCurrentXPUStream();
    const int64_t init_size = map_capacity_;
    q.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::range<1>(init_size), [=](sycl::id<1> idx) {
        keys_ptr[idx] = static_cast<int64_t>(-1);
        values_ptr[idx] = std::numeric_limits<int64_t>::lowest();
      });
    });

    const auto options = torch::TensorOptions().device(c10::DeviceType::XPU);
    indptr_ = torch::zeros(initial_node_capacity + 1, options.dtype(indptr_dtype));
    if (!has_original_edge_ids) {
      offset_ = torch::empty(indptr_.size(0) - 1, indptr_.options());
    }
    for (auto dtype : dtypes) {
      cached_edge_tensors_.push_back(
          torch::empty(num_edges, options.dtype(dtype)));
    }
  }

  ~GpuGraphCache() = default;

  std::tuple<torch::Tensor, torch::Tensor, int64_t, int64_t> Query(
      torch::Tensor seeds) {
    TORCH_CHECK(seeds.sizes().size() == 1, "Keys should be a 1D tensor.");
    std::lock_guard lock(mtx_);
    auto index_dtype = cached_edge_tensors_.at(0).scalar_type();

    return AT_DISPATCH_INDEX_TYPES(
        index_dtype, "GpuGraphCache::Query", ([&] {
          auto q = c10::xpu::getCurrentXPUStream();
          const dim3 block(kIntBlockSize);
          const dim3 grid((seeds.size(0) + kIntBlockSize - 1) / kIntBlockSize);

          while (map_size_ + seeds.size(0) >= static_cast<int64_t>(map_capacity_ * kDoubleLoadFactor)) {
            int64_t new_capacity = map_capacity_ * kIntGrowthFactor;
            Rehash(new_capacity);
          }

          auto positions = torch::empty_like(seeds);

          q.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(
                    sycl::range<1>(grid.x * block.x),
                    sycl::range<1>(block.x)),
                [=](sycl::nd_item<1> item) {
                  _QueryAndIncrement(
                      static_cast<int64_t>(seeds.size(0)),
                      seeds.data_ptr<index_t>(),
                      positions.data_ptr<index_t>(),
                      map_keys_.data_ptr<index_t>(),
                      map_values_.data_ptr<index_t>(),
                      map_capacity_);
                });
          });

          // Count thresholds, new, hits on CPU via copy
          auto positions_cpu = positions.cpu();
          auto pos_ptr = positions_cpu.data_ptr<index_t>();
          int64_t num_threshold = 0, num_new = 0, num_hit = 0;
          for (int64_t i = 0; i < seeds.size(0); i++) {
            auto val = pos_ptr[i];
            if (val == static_cast<index_t>(-threshold_)) num_threshold++;
            if (val == static_cast<index_t>(-1)) num_new++;
            if (val >= 0) num_hit++;
          }

          auto output_positions = torch::empty({num_hit}, seeds.options());
          auto output_indices = torch::empty({num_hit}, seeds.options());

          int64_t out_idx = 0;
          for (int64_t i = 0; i < seeds.size(0); i++) {
            if (pos_ptr[i] >= 0) {
              output_indices.data_ptr<index_t>()[out_idx] = static_cast<index_t>(i);
              output_positions.data_ptr<index_t>()[out_idx] = pos_ptr[i];
              out_idx++;
            }
          }

          map_size_ += num_new;

          return std::make_tuple(
              output_indices, output_positions, num_hit, num_threshold);
        }));
  }

  c10::intrusive_ptr<
      Future<std::tuple<torch::Tensor, torch::Tensor, int64_t, int64_t>>>
  QueryAsync(torch::Tensor seeds) {
    return async([=] { return Query(seeds); }, true);
  }

  std::tuple<torch::Tensor, std::vector<torch::Tensor>> Replace(
      torch::Tensor seeds, torch::Tensor indices, torch::Tensor positions,
      int64_t num_hit, int64_t num_threshold, torch::Tensor indptr,
      std::vector<torch::Tensor> edge_tensors) {
    const auto with_edge_ids = offset_.has_value();
    const auto num_tensors = edge_tensors.size() - with_edge_ids;
    std::lock_guard lock(mtx_);
    auto index_dtype = cached_edge_tensors_.at(0).scalar_type();

    return AT_DISPATCH_INDEX_TYPES(
        index_dtype, "GpuGraphCache::Replace", ([&] {
          using indices_t = index_t;
          return AT_DISPATCH_INDEX_TYPES(
              indptr_.scalar_type(), "GpuGraphCache::Replace::copy_prep", ([&] {
                using indptr_t = index_t;

                // If threshold nodes need to be inserted
                if (num_threshold > 0) {
                  auto missing_positions = positions.slice(0, num_hit);
                  auto missing_indices_cpu = indices.slice(0, num_hit).cpu();

                  auto threshold_val = static_cast<indices_t>(-threshold_);
                  auto mis_pos_cpu = missing_positions.cpu();
                  auto mis_pos_ptr = mis_pos_cpu.data_ptr<indices_t>();
                  auto mis_idx_ptr = missing_indices_cpu.data_ptr<indices_t>();

                  std::vector<indices_t> threshold_indices;
                  for (int64_t i = 0; i < mis_pos_cpu.size(0); i++) {
                    if (mis_pos_ptr[i] == threshold_val) {
                      threshold_indices.push_back(mis_idx_ptr[i]);
                    }
                  }

                  auto output_indices = torch::from_blob(
                      threshold_indices.data(),
                      {static_cast<int64_t>(threshold_indices.size())},
                      seeds.options()).clone().to(indices.device());

                  while (num_nodes_ + num_threshold >= indptr_.size(0)) {
                    auto new_indptr = torch::empty(
                        indptr_.size(0) * kIntGrowthFactor, indptr_.options());
                    new_indptr.slice(0, 0, indptr_.size(0)) = indptr_;
                    indptr_ = new_indptr;
                    if (offset_) {
                      auto new_offset =
                          torch::empty(indptr_.size(0) - 1, offset_->options());
                      new_offset.slice(0, 0, offset_->size(0)) = *offset_;
                      offset_ = new_offset;
                    }
                  }

                  while (num_nodes_ + num_threshold >= static_cast<int64_t>(map_capacity_ * kDoubleLoadFactor)) {
                    Rehash(map_capacity_ * kIntGrowthFactor);
                  }

                  // Insert into map
                  {
                    auto q = c10::xpu::getCurrentXPUStream();
                    const dim3 block(kIntBlockSize);
                    const dim3 grid(
                        (output_indices.size(0) + kIntBlockSize - 1) / kIntBlockSize);
                    q.submit([&](sycl::handler& cgh) {
                      cgh.parallel_for(
                          sycl::nd_range<1>(
                              sycl::range<1>(grid.x * block.x),
                              sycl::range<1>(block.x)),
                          [=](sycl::nd_item<1> item) {
                            _Insert(
                                output_indices.size(0),
                                static_cast<index_t>(num_nodes_),
                                seeds.data_ptr<index_t>(),
                                indices.data_ptr<index_t>(),
                                output_indices.data_ptr<index_t>(),
                                map_keys_.data_ptr<index_t>(),
                                map_values_.data_ptr<index_t>(),
                                map_capacity_);
                          });
                    });
                  }

                  // Update indptr
                  auto sindptr = edge_tensors[0].size(0) > 0
                                     ? indptr_.slice(0, 0, num_nodes_ + 1)
                                     : indptr_;
                  num_nodes_ += num_threshold;
                }

                return std::make_tuple(indptr_.slice(0, 0, 1), edge_tensors);
              }));
        }));
  }

  c10::intrusive_ptr<
      Future<std::tuple<torch::Tensor, std::vector<torch::Tensor>>>>
  ReplaceAsync(
      torch::Tensor seeds, torch::Tensor indices, torch::Tensor positions,
      int64_t num_hit, int64_t num_threshold, torch::Tensor indptr,
      std::vector<torch::Tensor> edge_tensors) {
    return async(
        [=] {
          return Replace(
              seeds, indices, positions, num_hit, num_threshold, indptr,
              edge_tensors);
        },
        true);
  }

  static c10::intrusive_ptr<GpuGraphCache> Create(
      const int64_t num_edges, const int64_t threshold,
      torch::ScalarType indptr_dtype, std::vector<torch::ScalarType> dtypes,
      bool has_original_edge_ids) {
    return c10::make_intrusive<GpuGraphCache>(
        num_edges, threshold, indptr_dtype, dtypes, has_original_edge_ids);
  }

 private:
  void Rehash(int64_t new_capacity) {
    auto new_keys = torch::empty(
        new_capacity,
        torch::TensorOptions().device(torch::kXPU).dtype(map_keys_.scalar_type()));
    auto new_values = torch::empty(
        new_capacity,
        torch::TensorOptions().device(torch::kXPU).dtype(map_values_.scalar_type()));

    auto q = c10::xpu::getCurrentXPUStream();
    q.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::range<1>(new_capacity), [=](sycl::id<1> idx) {
        reinterpret_cast<int64_t*>(new_keys.data_ptr())[idx] = static_cast<int64_t>(-1);
        reinterpret_cast<int64_t*>(new_values.data_ptr())[idx] = std::numeric_limits<int64_t>::lowest();
      });
    });

    // Copy old entries to new map
    auto old_keys_cpu = map_keys_.cpu();
    auto old_values_cpu = map_values_.cpu();
    auto old_keys_ptr = old_keys_cpu.data_ptr<int64_t>();
    auto old_values_ptr = old_values_cpu.data_ptr<int64_t>();

    std::vector<int64_t> new_keys_data(new_capacity, -1);
    std::vector<int64_t> new_values_data(new_capacity, std::numeric_limits<int64_t>::lowest());

    for (int64_t i = 0; i < map_capacity_; i++) {
      auto k = old_keys_ptr[i];
      if (k != static_cast<int64_t>(-1)) {
        uint64_t h = static_cast<uint64_t>(k);
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        int64_t idx = static_cast<int64_t>(h % static_cast<uint64_t>(new_capacity));
        while (new_keys_data[idx] != -1) {
          idx = (idx + 1) % new_capacity;
        }
        new_keys_data[idx] = k;
        new_values_data[idx] = old_values_ptr[i];
      }
    }

    auto new_keys_t = torch::from_blob(
        new_keys_data.data(), {new_capacity},
        torch::TensorOptions().dtype(map_keys_.scalar_type())).clone();
    auto new_values_t = torch::from_blob(
        new_values_data.data(), {new_capacity},
        torch::TensorOptions().dtype(map_values_.scalar_type())).clone();

    map_keys_ = new_keys_t.to(torch::Device(torch::kXPU));
    map_values_ = new_values_t.to(torch::Device(torch::kXPU));
    map_capacity_ = new_capacity;
  }

  torch::Tensor map_keys_;
  torch::Tensor map_values_;
  int64_t map_capacity_;
  int64_t threshold_;
  int64_t map_size_;
  int64_t num_nodes_;
  int64_t num_edges_;
  torch::Tensor indptr_;
  torch::optional<torch::Tensor> offset_;
  std::vector<torch::Tensor> cached_edge_tensors_;
  std::mutex mtx_;
};

TORCH_LIBRARY(graphbolt, m) {
  m.class_<GpuGraphCache>("GpuGraphCache")
      .def(torch::init<int64_t, int64_t, torch::ScalarType,
                        std::vector<torch::ScalarType>, bool>())
      .def("query", &GpuGraphCache::Query)
      .def("replace", &GpuGraphCache::Replace);
}

}  // namespace

}  // namespace sycl
}  // namespace graphbolt