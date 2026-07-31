/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/filter.cpp
 * @brief Object for selecting items in a set, or selecting items not in a set.
 */
#include <dgl/runtime/device_api.h>

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>

#include "../../runtime/sycl/sycl_common.h"
#include "../filter.h"
#include "./sycl_utils.h"

namespace dgl {
namespace array {
namespace sycl {

namespace {

template <typename IdType>
struct DeviceOrderedHashTable {
  struct Mapping {
    IdType key;
    IdType local;
    int64_t index;
  };

  typedef const Mapping* ConstIterator;

  static constexpr IdType kEmptyKey = static_cast<IdType>(-1);

  const Mapping* table_;
  size_t size_;

  DeviceOrderedHashTable() : table_(nullptr), size_(0) {}

  DeviceOrderedHashTable(const DeviceOrderedHashTable& other) = default;
  DeviceOrderedHashTable& operator=(const DeviceOrderedHashTable& other) =
      default;

  DeviceOrderedHashTable(const Mapping* table, size_t size)
      : table_(table), size_(size) {}

  bool Contains(const IdType id) const {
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
};

template <typename IdType>
class OrderedHashTable {
 public:
  static constexpr int kDefaultScale = 3;

  using Mapping = typename DeviceOrderedHashTable<IdType>::Mapping;

  OrderedHashTable(
      const size_t size, DGLContext ctx, sycl::queue& stream,
      const int scale = kDefaultScale)
      : ctx_(ctx) {
    size_t table_size = static_cast<size_t>(1)
                        << (dgl::sycl::_NumberOfBits(size) + scale);
    size_ = table_size;
    auto* device_api = runtime::DeviceAPI::Get(ctx);
    table_ = static_cast<Mapping*>(
        device_api->AllocWorkspace(ctx, sizeof(Mapping) * table_size));
    Mapping empty_val;
    empty_val.key = static_cast<IdType>(-1);
    empty_val.local = 0;
    empty_val.index = 0;
    for (size_t i = 0; i < table_size; ++i) {
      table_[i] = empty_val;
    }
    (void)stream;
  }

  ~OrderedHashTable() {
    auto* device_api = runtime::DeviceAPI::Get(ctx_);
    device_api->FreeWorkspace(ctx_, table_);
  }

  OrderedHashTable(const OrderedHashTable& other) = delete;
  OrderedHashTable& operator=(const OrderedHashTable& other) = delete;

  void FillWithUnique(
      const IdType* const input, const size_t num_input, sycl::queue& stream) {
    IdType num_unique = 0;
    for (size_t i = 0; i < num_input; ++i) {
      table_[i].key = input[i];
      table_[i].local = static_cast<IdType>(num_unique++);
      table_[i].index = static_cast<int64_t>(i);
    }
  }

  DeviceOrderedHashTable<IdType> DeviceHandle() const {
    return DeviceOrderedHashTable<IdType>(table_, size_);
  }

 private:
  Mapping* table_;
  size_t size_;
  DGLContext ctx_;
};

template <typename IdType, bool include>
void _IsInKernel(
    DeviceOrderedHashTable<IdType> table, const IdType* const array,
    const int64_t size, IdType* const mark, sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < size) {
    mark[idx] = table.Contains(array[idx]) ^ (!include);
  }
}

template <typename IdType>
void _InsertKernel(
    const IdType* const prefix, const int64_t size, IdType* const result,
    sycl::nd_item<1> item) {
  const int64_t idx = item.get_global_id(0);
  if (idx < size) {
    if (prefix[idx] != prefix[idx + 1]) {
      result[prefix[idx]] = idx;
    }
  }
}

template <typename IdType, bool include>
IdArray _PerformFilter(const OrderedHashTable<IdType>& table, IdArray test) {
  const auto& ctx = test->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  const int64_t size = test->shape[0];
  auto& queue = runtime::getCurrentSYCLQueue();

  if (size == 0) {
    return test;
  }

  IdType* prefix = static_cast<IdType*>(
      device->AllocWorkspace(ctx, sizeof(IdType) * (size + 1)));

  IdArray result = aten::NewIdArray(size, ctx, sizeof(IdType) * 8);

  {
    const int nt = dgl::sycl::FindNumThreads(size);
    const int nb = (size + nt - 1) / nt;
    auto dh = table.DeviceHandle();
    SYCL_KERNEL_CALL(
        (_IsInKernel<IdType, include>), nb, nt, 0, queue, dh,
        static_cast<const IdType*>(test->data), size, prefix, item);
  }

  {
    auto policy = oneapi::dpl::execution::make_device_policy(queue);
    oneapi::dpl::exclusive_scan(
        policy, prefix, prefix + size + 1, prefix, IdType(0));
  }

  IdType num_unique;
  device->CopyDataFromTo(
      prefix + size, 0, &num_unique, 0, sizeof(num_unique), ctx,
      DGLContext{kDGLCPU, 0}, test->dtype);

  {
    const int nt = dgl::sycl::FindNumThreads(size);
    const int nb = (size + nt - 1) / nt;
    SYCL_KERNEL_CALL(
        _InsertKernel, nb, nt, 0, queue, prefix, size,
        static_cast<IdType*>(result->data), item);
  }
  device->FreeWorkspace(ctx, prefix);

  return result.CreateView({num_unique}, result->dtype);
}

template <typename IdType>
class SYCLFilterSet : public Filter {
 public:
  explicit SYCLFilterSet(IdArray array)
      : table_(array->shape[0], array->ctx, runtime::getCurrentSYCLQueue()) {
    auto& queue = runtime::getCurrentSYCLQueue();
    table_.FillWithUnique(
        static_cast<const IdType*>(array->data), array->shape[0], queue);
  }

  IdArray find_included_indices(IdArray test) override {
    return _PerformFilter<IdType, true>(table_, test);
  }

  IdArray find_excluded_indices(IdArray test) override {
    return _PerformFilter<IdType, false>(table_, test);
  }

 private:
  OrderedHashTable<IdType> table_;
};

}  // namespace

template <DGLDeviceType XPU, typename IdType>
FilterRef CreateSetFilter(IdArray set) {
  return FilterRef(std::make_shared<SYCLFilterSet<IdType>>(set));
}

template FilterRef CreateSetFilter<kDGLSYCL, int32_t>(IdArray set);
template FilterRef CreateSetFilter<kDGLSYCL, int64_t>(IdArray set);

}  // namespace sycl
}  // namespace array
}  // namespace dgl