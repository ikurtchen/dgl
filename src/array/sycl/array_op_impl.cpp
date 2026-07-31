/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/array_op_impl.cpp
 * @brief Array operator SYCL implementation
 */
#include <dgl/array.h>

#include "../../runtime/sycl/sycl_common.h"
#include "../arith.h"
#include "./sycl_utils.h"

namespace dgl {
using runtime::NDArray;
using namespace dgl::sycl;
namespace aten {
namespace impl {

///////////////////////////// BinaryElewise /////////////////////////////

template <typename IdType, typename Op>
void _BinaryElewiseKernel(
    const IdType* lhs, const IdType* rhs, IdType* out, int64_t length,
    sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = Op::Call(lhs[tx], rhs[tx]);
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType, typename Op>
IdArray BinaryElewise(IdArray lhs, IdArray rhs) {
  const int64_t len = lhs->shape[0];
  IdArray ret = NewIdArray(lhs->shape[0], lhs->ctx, lhs->dtype.bits);
  const IdType* lhs_data = static_cast<IdType*>(lhs->data);
  const IdType* rhs_data = static_cast<IdType*>(rhs->data);
  IdType* ret_data = static_cast<IdType*>(ret->data);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(len);
  int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_BinaryElewiseKernel<IdType, Op>), nb, nt, 0, queue, lhs_data, rhs_data,
      ret_data, len, item);
  return ret;
}

template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Add>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Sub>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Mul>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Div>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Mod>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::GT>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::LT>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::GE>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::LE>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::EQ>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::NE>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Add>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Sub>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Mul>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Div>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Mod>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::GT>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::LT>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::GE>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::LE>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::EQ>(
    IdArray lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::NE>(
    IdArray lhs, IdArray rhs);

template <typename IdType, typename Op>
void _BinaryElewiseKernel(
    const IdType* lhs, IdType rhs, IdType* out, int64_t length,
    sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = Op::Call(lhs[tx], rhs);
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType, typename Op>
IdArray BinaryElewise(IdArray lhs, IdType rhs) {
  const int64_t len = lhs->shape[0];
  IdArray ret = NewIdArray(lhs->shape[0], lhs->ctx, lhs->dtype.bits);
  const IdType* lhs_data = static_cast<IdType*>(lhs->data);
  IdType* ret_data = static_cast<IdType*>(ret->data);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(len);
  int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_BinaryElewiseKernel<IdType, Op>), nb, nt, 0, queue, lhs_data, rhs,
      ret_data, len, item);
  return ret;
}

template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Add>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Sub>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Mul>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Div>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Mod>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::GT>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::LT>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::GE>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::LE>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::EQ>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::NE>(
    IdArray lhs, int32_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Add>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Sub>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Mul>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Div>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Mod>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::GT>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::LT>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::GE>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::LE>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::EQ>(
    IdArray lhs, int64_t rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::NE>(
    IdArray lhs, int64_t rhs);

template <typename IdType, typename Op>
void _BinaryElewiseKernel(
    IdType lhs, const IdType* rhs, IdType* out, int64_t length,
    sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = Op::Call(lhs, rhs[tx]);
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType, typename Op>
IdArray BinaryElewise(IdType lhs, IdArray rhs) {
  const int64_t len = rhs->shape[0];
  IdArray ret = NewIdArray(rhs->shape[0], rhs->ctx, rhs->dtype.bits);
  const IdType* rhs_data = static_cast<IdType*>(rhs->data);
  IdType* ret_data = static_cast<IdType*>(ret->data);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(len);
  int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_BinaryElewiseKernel<IdType, Op>), nb, nt, 0, queue, lhs, rhs_data,
      ret_data, len, item);
  return ret;
}

template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Add>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Sub>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Mul>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Div>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::Mod>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::GT>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::LT>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::GE>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::LE>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::EQ>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int32_t, arith::NE>(
    int32_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Add>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Sub>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Mul>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Div>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::Mod>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::GT>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::LT>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::GE>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::LE>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::EQ>(
    int64_t lhs, IdArray rhs);
template IdArray BinaryElewise<kDGLSYCL, int64_t, arith::NE>(
    int64_t lhs, IdArray rhs);

template <typename IdType, typename Op>
void _UnaryElewiseKernel(
    const IdType* lhs, IdType* out, int64_t length, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = Op::Call(lhs[tx]);
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType, typename Op>
IdArray UnaryElewise(IdArray lhs) {
  const int64_t len = lhs->shape[0];
  IdArray ret = NewIdArray(lhs->shape[0], lhs->ctx, lhs->dtype.bits);
  const IdType* lhs_data = static_cast<IdType*>(lhs->data);
  IdType* ret_data = static_cast<IdType*>(ret->data);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(len);
  int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_UnaryElewiseKernel<IdType, Op>), nb, nt, 0, queue, lhs_data, ret_data,
      len, item);
  return ret;
}

template IdArray UnaryElewise<kDGLSYCL, int32_t, arith::Neg>(IdArray lhs);
template IdArray UnaryElewise<kDGLSYCL, int64_t, arith::Neg>(IdArray lhs);

///////////////////////////// Full /////////////////////////////

template <typename DType>
void _FullKernel(
    DType* out, int64_t length, DType val, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = val;
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename DType>
NDArray Full(DType val, int64_t length, DGLContext ctx) {
  NDArray ret = NDArray::Empty({length}, DGLDataTypeTraits<DType>::dtype, ctx);
  DType* ret_data = static_cast<DType*>(ret->data);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(length);
  int nb = (length + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_FullKernel<DType>), nb, nt, 0, queue, ret_data, length, val, item);
  return ret;
}

template IdArray Full<kDGLSYCL, int32_t>(
    int32_t val, int64_t length, DGLContext ctx);
template IdArray Full<kDGLSYCL, int64_t>(
    int64_t val, int64_t length, DGLContext ctx);
template IdArray Full<kDGLSYCL, float>(
    float val, int64_t length, DGLContext ctx);
template IdArray Full<kDGLSYCL, double>(
    double val, int64_t length, DGLContext ctx);

///////////////////////////// Range /////////////////////////////

template <typename IdType>
void _RangeKernel(
    IdType* out, IdType low, IdType length, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = low + tx;
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
IdArray Range(IdType low, IdType high, DGLContext ctx) {
  CHECK(high >= low) << "high must be bigger than low";
  const IdType length = high - low;
  IdArray ret = NewIdArray(length, ctx, sizeof(IdType) * 8);
  if (length == 0) return ret;
  IdType* ret_data = static_cast<IdType*>(ret->data);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(length);
  int nb = (length + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_RangeKernel<IdType>), nb, nt, 0, queue, ret_data, low, length, item);
  return ret;
}

template IdArray Range<kDGLSYCL, int32_t>(int32_t, int32_t, DGLContext);
template IdArray Range<kDGLSYCL, int64_t>(int64_t, int64_t, DGLContext);

///////////////////////////// Relabel_ //////////////////////////////

template <typename IdType>
class DeviceOrderedHashTable {
 public:
  struct Mapping {
    IdType key;
    IdType local;
    int64_t index;
  };

  typedef const Mapping* ConstIterator;

  DeviceOrderedHashTable(const DeviceOrderedHashTable& other) = default;
  DeviceOrderedHashTable& operator=(const DeviceOrderedHashTable& other) =
      default;

  explicit DeviceOrderedHashTable(const Mapping* table, size_t size)
      : table_(table), size_(size) {}

  ConstIterator Search(const IdType id) const {
    const IdType pos = SearchForPosition(id);
    return &table_[pos];
  }

  bool Contains(const IdType id) const {
    IdType pos = Hash(id);
    IdType delta = 1;
    while (table_[pos].key != kEmptyKey) {
      if (table_[pos].key == id) {
        return true;
      }
      pos = Hash(pos + delta);
      delta += 1;
    }
    return false;
  }

 private:
  static constexpr IdType kEmptyKey = static_cast<IdType>(-1);
  const Mapping* table_;
  size_t size_;

  IdType SearchForPosition(const IdType id) const {
    IdType pos = Hash(id);
    IdType delta = 1;
    while (table_[pos].key != id) {
      assert(table_[pos].key != kEmptyKey);
      pos = Hash(pos + delta);
      delta += 1;
    }
    return pos;
  }

  size_t Hash(const IdType id) const { return id % size_; }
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
                        << (_NumberOfBits(size) + scale);
    size_ = table_size;
    auto* device_api = runtime::DeviceAPI::Get(ctx);
    table_ = static_cast<Mapping*>(
        device_api->AllocWorkspace(ctx, sizeof(Mapping) * table_size));
    // Initialize to all -1 (kEmptyKey)
    Mapping empty_val;
    empty_val.key = static_cast<IdType>(-1);
    empty_val.local = 0;
    empty_val.index = 0;
    for (size_t i = 0; i < table_size; ++i) {
      table_[i] = empty_val;
    }
    (void)stream;  // initialization is host-side for now
  }

  ~OrderedHashTable() {
    auto* device_api = runtime::DeviceAPI::Get(ctx_);
    device_api->FreeWorkspace(ctx_, table_);
  }

  OrderedHashTable(const OrderedHashTable& other) = delete;
  OrderedHashTable& operator=(const OrderedHashTable& other) = delete;

  void FillWithDuplicates(
      const IdType* const input, const size_t num_input, IdType* const unique,
      int64_t* const num_unique, sycl::queue& stream) {
    auto& queue = stream;
    // Host-side: use a temporary CPU hashtable to fill
    // Then copy to device. This is a simplified approach for the SYCL backend.
    // A full device-side GPU hashtable insertion would require atomics.
    // For correctness, we do this on the host and copy results to device.
    for (size_t i = 0; i < num_input; ++i) {
      IdType key = input[i];
      IdType pos = key % size_;
      IdType delta = 1;
      while (table_[pos].key != static_cast<IdType>(-1)) {
        if (table_[pos].key == key) break;
        pos = (pos + delta) % size_;
        delta += 1;
      }
      if (table_[pos].key == static_cast<IdType>(-1)) {
        table_[pos].key = key;
        table_[pos].local = static_cast<IdType>(*num_unique);
        table_[pos].index = static_cast<int64_t>(i);
        unique[*num_unique] = key;
        (*num_unique)++;
      }
    }
  }

  void FillWithUnique(
      const IdType* const input, const size_t num_input, sycl::queue& stream) {
    int64_t num_unique = 0;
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

template <typename IdType>
void _RelabelKernel(
    IdType* out, int64_t length,
    DeviceOrderedHashTable<IdType> table,
    sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = table.Search(out[tx])->local;
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
IdArray Relabel_(const std::vector<IdArray>& arrays) {
  IdArray all_nodes = Concat(arrays);
  const int64_t total_length = all_nodes->shape[0];

  if (total_length == 0) {
    return all_nodes;
  }

  const auto& ctx = arrays[0]->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();

  OrderedHashTable<IdType> node_map(total_length, ctx, queue);
  int64_t num_induced = 0;
  int64_t* num_induced_device =
      static_cast<int64_t*>(device->AllocWorkspace(ctx, sizeof(int64_t)));
  IdArray induced_nodes = NewIdArray(total_length, ctx, sizeof(IdType) * 8);

  // zero-initialize num_induced_device
  int64_t zero_val = 0;
  device->CopyDataFromTo(
      &zero_val, 0, num_induced_device, 0, sizeof(int64_t),
      DGLContext{kDGLCPU, 0}, ctx,
      DGLDataType{kDGLInt, 64, 1});

  node_map.FillWithDuplicates(
      all_nodes.Ptr<IdType>(), all_nodes->shape[0], induced_nodes.Ptr<IdType>(),
      num_induced_device, queue);

  device->CopyDataFromTo(
      num_induced_device, 0, &num_induced, 0, sizeof(num_induced), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataType{kDGLInt, 64, 1});

  queue.wait();
  device->FreeWorkspace(ctx, num_induced_device);

  induced_nodes->shape[0] = num_induced;

  const int nt = 128;
  for (IdArray arr : arrays) {
    const int64_t length = arr->shape[0];
    int nb = (length + nt - 1) / nt;
    SYCL_KERNEL_CALL(
        (_RelabelKernel<IdType>), nb, nt, 0, queue, arr.Ptr<IdType>(), length,
        node_map.DeviceHandle(), item);
  }

  return induced_nodes;
}

template IdArray Relabel_<kDGLSYCL, int32_t>(
    const std::vector<IdArray>& arrays);
template IdArray Relabel_<kDGLSYCL, int64_t>(
    const std::vector<IdArray>& arrays);

///////////////////////////// AsNumBits /////////////////////////////

template <typename InType, typename OutType>
void _CastKernel(
    const InType* in, OutType* out, size_t length, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    out[tx] = in[tx];
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
IdArray AsNumBits(IdArray arr, uint8_t bits) {
  const std::vector<int64_t> shape(arr->shape, arr->shape + arr->ndim);
  IdArray ret = IdArray::Empty(shape, DGLDataType{kDGLInt, bits, 1}, arr->ctx);
  const int64_t length = ret.NumElements();
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(length);
  int nb = (length + nt - 1) / nt;
  if (bits == 32) {
    SYCL_KERNEL_CALL(
        (_CastKernel<IdType, int32_t>), nb, nt, 0, queue,
        static_cast<IdType*>(arr->data), static_cast<int32_t*>(ret->data),
        length, item);
  } else {
    SYCL_KERNEL_CALL(
        (_CastKernel<IdType, int64_t>), nb, nt, 0, queue,
        static_cast<IdType*>(arr->data), static_cast<int64_t*>(ret->data),
        length, item);
  }
  return ret;
}

template IdArray AsNumBits<kDGLSYCL, int32_t>(IdArray arr, uint8_t bits);
template IdArray AsNumBits<kDGLSYCL, int64_t>(IdArray arr, uint8_t bits);

}  // namespace impl
}  // namespace aten
}  // namespace dgl