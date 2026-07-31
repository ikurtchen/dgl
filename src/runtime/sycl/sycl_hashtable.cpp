/**
 *  Copyright (c) 2024 by Contributors
 * @file runtime/sycl/sycl_hashtable.cpp
 * @brief SYCL GPU hashtable implementation
 */
#include <cassert>
#include <cmath>

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>

#include "sycl_common.h"

namespace dgl {
namespace runtime {

constexpr static const int BLOCK_SIZE = 256;
constexpr static const size_t TILE_SIZE = 1024;

template <typename IdType>
class DeviceOrderedHashTable {
 public:
  struct Mapping {
    IdType key;
    IdType local;
    int64_t index;
  };

  typedef const Mapping* ConstIterator;

  static constexpr IdType kEmptyKey = static_cast<IdType>(-1);

  DeviceOrderedHashTable() : table_(nullptr), size_(0) {}

  DeviceOrderedHashTable(const DeviceOrderedHashTable& other) = default;
  DeviceOrderedHashTable& operator=(const DeviceOrderedHashTable& other) =
      default;

  inline ConstIterator Search(const IdType id) const {
    const IdType pos = SearchForPosition(id);
    return &table_[pos];
  }

  inline bool Contains(const IdType id) const {
    IdType pos = id % size_;
    IdType delta = 1;
    while (table_[pos].key != kEmptyKey) {
      if (table_[pos].key == id) {
        return true;
      }
      pos = (pos + delta) % size_;
      delta += 1;
    }
    return false;
  }

  inline size_t Hash(const IdType id) const { return id % size_; }

 protected:
  const Mapping* table_;
  size_t size_;

  explicit DeviceOrderedHashTable(const Mapping* table, size_t size)
      : table_(table), size_(size) {}

  inline IdType SearchForPosition(const IdType id) const {
    IdType pos = Hash(id);
    IdType delta = 1;
    while (table_[pos].key != id) {
      assert(table_[pos].key != kEmptyKey);
      pos = (pos + delta) % size_;
      delta += 1;
    }
    assert(static_cast<size_t>(pos) < size_);
    return pos;
  }

  template <typename>
  friend class OrderedHashTable;
};

template <typename IdType>
class MutableDeviceOrderedHashTable : public DeviceOrderedHashTable<IdType> {
 public:
  typedef typename DeviceOrderedHashTable<IdType>::Mapping* Iterator;
  static constexpr IdType kEmptyKey =
      DeviceOrderedHashTable<IdType>::kEmptyKey;

  explicit MutableDeviceOrderedHashTable(
      typename DeviceOrderedHashTable<IdType>::Mapping* table, size_t size)
      : DeviceOrderedHashTable<IdType>(table, size), table_(table) {}

  inline Iterator Search(const IdType id) {
    const IdType pos = this->SearchForPosition(id);
    return &table_[pos];
  }

  inline bool AttemptInsertAt(
      const size_t pos, const IdType id, const size_t index) {
    sycl::atomic_ref<IdType, sycl::memory_order::relaxed,
                     sycl::memory_scope::device>
        key_ref(table_[pos].key);
    IdType expected = kEmptyKey;
    bool exchanged = key_ref.compare_exchange_strong(expected, id);
    if (exchanged || expected == id) {
      sycl::atomic_ref<int64_t, sycl::memory_order::relaxed,
                       sycl::memory_scope::device>
          idx_ref(table_[pos].index);
      int64_t old =
          idx_ref.fetch_min(static_cast<int64_t>(index));
      (void)old;
      return true;
    } else {
      return false;
    }
  }

  inline Iterator Insert(const IdType id, const size_t index) {
    size_t pos = this->Hash(id);
    IdType delta = 1;
    while (!AttemptInsertAt(pos, id, index)) {
      pos = (pos + delta) % this->size_;
      delta += 1;
    }
    return &table_[pos];
  }

 private:
  typename DeviceOrderedHashTable<IdType>::Mapping* table_;
};

size_t TableSize(const size_t num, const int scale) {
  const size_t next_pow2 =
      1 << static_cast<size_t>(1 + std::log2(num >> 1));
  return next_pow2 << scale;
}

namespace {

template <typename IdType, int BS, size_t TS>
void generate_hashmap_duplicates(
    const IdType* const items, const int64_t num_items,
    typename DeviceOrderedHashTable<IdType>::Mapping* table_mutable,
    size_t table_size, sycl::nd_item<1> item) {
  assert(BS == static_cast<int>(item.get_local_range(0)));

  MutableDeviceOrderedHashTable<IdType> table(table_mutable, table_size);

  const size_t block_start = TS * item.get_group(0);
  const size_t block_end = TS * (item.get_group(0) + 1);

  for (size_t index = item.get_local_id(0) + block_start; index < block_end;
       index += BS) {
    if (index < static_cast<size_t>(num_items)) {
      table.Insert(items[index], index);
    }
  }
}

template <typename IdType, int BS, size_t TS>
void generate_hashmap_unique(
    const IdType* const items, const int64_t num_items,
    typename DeviceOrderedHashTable<IdType>::Mapping* table_mutable,
    size_t table_size, sycl::nd_item<1> item) {
  assert(BS == static_cast<int>(item.get_local_range(0)));

  using Iterator =
      typename MutableDeviceOrderedHashTable<IdType>::Iterator;

  MutableDeviceOrderedHashTable<IdType> table(table_mutable, table_size);

  const size_t block_start = TS * item.get_group(0);
  const size_t block_end = TS * (item.get_group(0) + 1);

  for (size_t index = item.get_local_id(0) + block_start; index < block_end;
       index += BS) {
    if (index < static_cast<size_t>(num_items)) {
      const Iterator pos = table.Insert(items[index], index);
      pos->local = static_cast<IdType>(index);
    }
  }
}

template <typename IdType, int BS, size_t TS>
void count_hashmap(
    const IdType* items, const size_t num_items,
    const typename DeviceOrderedHashTable<IdType>::Mapping* table,
    size_t table_size, IdType* const num_unique, sycl::nd_item<1> item) {
  assert(BS == static_cast<int>(item.get_local_range(0)));
  (void)table_size;

  DeviceOrderedHashTable<IdType> device_table(table, table_size);

  const size_t block_start = TS * item.get_group(0);
  const size_t block_end = TS * (item.get_group(0) + 1);

  IdType count = 0;

  for (size_t index = item.get_local_id(0) + block_start; index < block_end;
       index += BS) {
    if (index < num_items) {
      const auto& mapping = *device_table.Search(items[index]);
      if (mapping.index == static_cast<int64_t>(index)) {
        ++count;
      }
    }
  }

  IdType block_sum =
      sycl::reduce_over_group(item.get_group(), count, sycl::plus<IdType>());

  if (item.get_local_id(0) == 0) {
    num_unique[item.get_group(0)] = block_sum;
    if (item.get_group(0) == 0) {
      num_unique[item.get_group_range(0)] = 0;
    }
  }
}

template <typename IdType, int BS, size_t TS>
void compact_hashmap(
    const IdType* const items, const size_t num_items,
    typename DeviceOrderedHashTable<IdType>::Mapping* table_mutable,
    size_t table_size, const IdType* const num_items_prefix,
    IdType* const unique_items, int64_t* const num_unique_items,
    sycl::nd_item<1> item) {
  assert(BS == static_cast<int>(item.get_local_range(0)));
  (void)table_size;

  using FlagType = uint16_t;

  constexpr const int32_t VALS_PER_THREAD = TS / BS;

  MutableDeviceOrderedHashTable<IdType> mutable_table(
      table_mutable, table_size);

  const IdType offset = num_items_prefix[item.get_group(0)];

  const uint32_t lid = item.get_local_id(0);

  sycl::local_accessor<FlagType, 1> scratch(
      sycl::range<1>(BS), item.get_group());

  for (int32_t i = 0; i < VALS_PER_THREAD; ++i) {
    const IdType index =
        item.get_local_id(0) + i * BS + item.get_group(0) * TS;

    FlagType flag;
    typename DeviceOrderedHashTable<IdType>::Mapping* kv;
    if (index < num_items) {
      kv = mutable_table.Search(items[index]);
      flag = kv->index == static_cast<int64_t>(index);
    } else {
      flag = 0;
    }

    if (!flag) {
      kv = nullptr;
    }

    // Write flag to local memory
    scratch[lid] = flag;
    item.barrier(sycl::access::fence_space::local_space);

    // Single-thread exclusive scan for simplicity and correctness
    if (lid == 0) {
      FlagType prefix = 0;
      for (uint32_t j = 0; j < BS; ++j) {
        FlagType v = scratch[j];
        scratch[j] = prefix;
        prefix += v;
      }
    }
    item.barrier(sycl::access::fence_space::local_space);

    flag = scratch[lid];

    if (kv) {
      const IdType pos = offset + flag;
      kv->local = pos;
      unique_items[pos] = items[index];
    }
  }

  if (item.get_local_id(0) == 0 && item.get_group(0) == 0) {
    *num_unique_items = num_items_prefix[item.get_group_range(0)];
  }
}

}  // namespace

template <typename IdType>
class OrderedHashTable {
 public:
  static constexpr int kDefaultScale = 3;

  using Mapping = typename DeviceOrderedHashTable<IdType>::Mapping;

  OrderedHashTable(
      const size_t size, DGLContext ctx, sycl::queue& stream,
      const int scale = kDefaultScale)
      : table_(nullptr), size_(TableSize(size, scale)), ctx_(ctx) {
    CHECK_GT(scale, 0);

    auto device = runtime::DeviceAPI::Get(ctx_);
    table_ = static_cast<Mapping*>(
        device->AllocWorkspace(ctx_, sizeof(Mapping) * size_));

    Mapping empty_val;
    empty_val.key = DeviceOrderedHashTable<IdType>::kEmptyKey;
    empty_val.local = 0;
    empty_val.index = 0;

    for (size_t i = 0; i < size_; ++i) {
      table_[i] = empty_val;
    }
    (void)stream;
  }

  ~OrderedHashTable() {
    auto device = runtime::DeviceAPI::Get(ctx_);
    device->FreeWorkspace(ctx_, table_);
  }

  OrderedHashTable(const OrderedHashTable& other) = delete;
  OrderedHashTable& operator=(const OrderedHashTable& other) = delete;

  DeviceOrderedHashTable<IdType> DeviceHandle() const {
    return DeviceOrderedHashTable<IdType>(table_, size_);
  }

  void FillWithDuplicates(
      const IdType* const input, const size_t num_input, IdType* const unique,
      int64_t* const num_unique, sycl::queue& stream) {
    auto device = runtime::DeviceAPI::Get(ctx_);

    const int64_t num_tiles = (num_input + TILE_SIZE - 1) / TILE_SIZE;

    if (num_tiles == 0) {
      *num_unique = 0;
      return;
    }

    {
      stream.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(num_tiles * BLOCK_SIZE),
                sycl::range<1>(BLOCK_SIZE)),
            [=](sycl::nd_item<1> item) {
              generate_hashmap_duplicates<IdType, BLOCK_SIZE, TILE_SIZE>(
                  input, num_input, table_, size_, item);
            });
      });
    }

    IdType* item_prefix = static_cast<IdType*>(
        device->AllocWorkspace(ctx_, sizeof(IdType) * (num_tiles + 1)));

    {
      stream.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(num_tiles * BLOCK_SIZE),
                sycl::range<1>(BLOCK_SIZE)),
            [=](sycl::nd_item<1> item) {
              count_hashmap<IdType, BLOCK_SIZE, TILE_SIZE>(
                  input, num_input, table_, size_, item_prefix, item);
            });
      });
    }

    {
      auto policy = oneapi::dpl::execution::make_device_policy(stream);
      oneapi::dpl::exclusive_scan(
          policy, item_prefix, item_prefix + num_tiles + 1, item_prefix,
          IdType(0));
    }

    {
      stream.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<uint16_t, 1> scratch(
            sycl::range<1>(BLOCK_SIZE), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(num_tiles * BLOCK_SIZE),
                sycl::range<1>(BLOCK_SIZE)),
            [=](sycl::nd_item<1> item) {
              compact_hashmap<IdType, BLOCK_SIZE, TILE_SIZE>(
                  input, num_input, table_, size_, item_prefix, unique,
                  num_unique, item);
            });
      });
    }

    device->FreeWorkspace(ctx_, item_prefix);
  }

  void FillWithUnique(
      const IdType* const input, const size_t num_input, sycl::queue& stream) {
    const int64_t num_tiles = (num_input + TILE_SIZE - 1) / TILE_SIZE;

    if (num_tiles == 0) return;

    stream.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(
          sycl::nd_range<1>(
              sycl::range<1>(num_tiles * BLOCK_SIZE),
              sycl::range<1>(BLOCK_SIZE)),
          [=](sycl::nd_item<1> item) {
            generate_hashmap_unique<IdType, BLOCK_SIZE, TILE_SIZE>(
                input, num_input, table_, size_, item);
          });
    });
  }

 private:
  Mapping* table_;
  size_t size_;
  DGLContext ctx_;
};

template class OrderedHashTable<int32_t>;
template class OrderedHashTable<int64_t>;

}  // namespace runtime
}  // namespace dgl