/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/array_index_select.cpp
 * @brief Array index select SYCL implementation
 */
#include <dgl/array.h>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {
using runtime::NDArray;
using namespace dgl::sycl;
namespace aten {
namespace impl {

///////////////////////////// IndexSelectSingleKernel /////////////////////////////

template <typename DType, typename IdType>
void IndexSelectSingleKernel(
    const DType* array, const IdType* index, const int64_t length,
    const int64_t arr_len, DType* out, const int64_t* perm,
    sycl::nd_item<1> item) {
  int64_t tx = item.get_global_id(0);
  int64_t stride_x = item.get_global_range(0);
  while (tx < length) {
    assert(index[tx] >= 0 && index[tx] < arr_len);
    const auto out_row = perm ? perm[tx] : tx;
    out[out_row] = array[index[tx]];
    tx += stride_x;
  }
}

///////////////////////////// IndexSelectMultiKernel /////////////////////////////

template <typename DType, typename IdType>
void IndexSelectMultiKernel(
    const DType* const array, const int64_t num_feat, const IdType* const index,
    const int64_t length, const int64_t arr_len, DType* const out,
    const int64_t* perm, sycl::nd_item<2> item) {
  int64_t out_row_index =
      item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);

  const int64_t stride = item.get_local_range(1) * item.get_group_range(0);

  while (out_row_index < length) {
    int64_t col = item.get_local_id(0);
    const int64_t in_row = index[out_row_index];
    assert(in_row >= 0 && in_row < arr_len);
    const auto out_row = perm ? perm[out_row_index] : out_row_index;
    while (col < num_feat) {
      out[out_row * num_feat + col] = array[in_row * num_feat + col];
      col += item.get_local_range(0);
    }
    out_row_index += stride;
  }
}

///////////////////////////// IndexScatterSingleKernel /////////////////////////////

template <typename DType, typename IdType>
void IndexScatterSingleKernel(
    const DType* array, const IdType* index, const int64_t length,
    const int64_t arr_len, DType* out, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    assert(index[tx] >= 0 && index[tx] < arr_len);
    out[index[tx]] = array[tx];
    tx += stride_x;
  }
}

///////////////////////////// IndexScatterMultiKernel /////////////////////////////

template <typename DType, typename IdType>
void IndexScatterMultiKernel(
    const DType* const array, const int64_t num_feat, const IdType* const index,
    const int64_t length, const int64_t arr_len, DType* const out,
    sycl::nd_item<2> item) {
  int64_t in_row =
      item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);

  const int64_t stride = item.get_local_range(1) * item.get_group_range(0);

  while (in_row < length) {
    int64_t col = item.get_local_id(0);
    const int64_t out_row = index[in_row];
    assert(out_row >= 0 && out_row < arr_len);
    while (col < num_feat) {
      out[out_row * num_feat + col] = array[in_row * num_feat + col];
      col += item.get_local_range(0);
    }
    in_row += stride;
  }
}

///////////////////////////// Host launcher: IndexSelect /////////////////////////////

template <DGLDeviceType XPU, typename DType, typename IdType>
NDArray IndexSelect(NDArray array, IdArray index) {
  const int64_t arr_len = array->shape[0];
  const int64_t len = index->shape[0];
  int64_t num_feat = 1;
  std::vector<int64_t> shape{len};
  for (int d = 1; d < array->ndim; ++d) {
    num_feat *= array->shape[d];
    shape.emplace_back(array->shape[d]);
  }

  NDArray ret = NDArray::Empty(shape, array->dtype, index->ctx);
  if (len == 0 || arr_len * num_feat == 0) return ret;
  DType* ret_data = static_cast<DType*>(ret->data);

  const DType* array_data = static_cast<DType*>(array->data);
  const IdType* idx_data = static_cast<IdType*>(index->data);

  auto& queue = runtime::getCurrentSYCLQueue();
  if (num_feat == 1) {
    const int nt = FindNumThreads(len);
    const int nb = (len + nt - 1) / nt;
    SYCL_KERNEL_CALL(
        (IndexSelectSingleKernel<DType, IdType>), nb, nt, 0, queue,
        array_data, idx_data, len, arr_len, ret_data,
        static_cast<const int64_t*>(nullptr), item);
  } else {
    size_t block_x = 256;
    size_t block_y = 1;
    while (block_x >= static_cast<size_t>(2 * num_feat)) {
      block_x /= 2;
      block_y *= 2;
    }
    const size_t grid = (len + block_y - 1) / block_y;
    if (grid > 0 && block_x * block_y > 0) {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<IndexSelectMultiKernel<DType, IdType>>(
            sycl::nd_range<2>(
                sycl::range<2>(grid * block_y, block_x),
                sycl::range<2>(block_y, block_x)),
            [=](sycl::nd_item<2> item) {
              IndexSelectMultiKernel<DType, IdType>(
                  array_data, num_feat, idx_data, len, arr_len, ret_data,
                  static_cast<const int64_t*>(nullptr), item);
            });
      });
    }
  }
  return ret;
}

template NDArray IndexSelect<kDGLSYCL, int32_t, int32_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, int32_t, int64_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, int64_t, int32_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, int64_t, int64_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, sycl::half, int32_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, sycl::half, int64_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, float, int32_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, float, int64_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, double, int32_t>(NDArray, IdArray);
template NDArray IndexSelect<kDGLSYCL, double, int64_t>(NDArray, IdArray);

///////////////////////////// Host launcher: IndexSelect (scalar) /////////////////////////////

template <DGLDeviceType XPU, typename DType>
DType IndexSelect(NDArray array, int64_t index) {
  auto device = runtime::DeviceAPI::Get(array->ctx);
  DType ret = static_cast<DType>(0.0f);
  device->CopyDataFromTo(
      static_cast<DType*>(array->data) + index, 0, &ret, 0, sizeof(DType),
      array->ctx, DGLContext{kDGLCPU, 0}, array->dtype);
  return ret;
}

template int32_t IndexSelect<kDGLSYCL, int32_t>(NDArray array, int64_t index);
template int64_t IndexSelect<kDGLSYCL, int64_t>(NDArray array, int64_t index);
template uint32_t IndexSelect<kDGLSYCL, uint32_t>(NDArray array, int64_t index);
template uint64_t IndexSelect<kDGLSYCL, uint64_t>(NDArray array, int64_t index);
template sycl::half IndexSelect<kDGLSYCL, sycl::half>(
    NDArray array, int64_t index);
template float IndexSelect<kDGLSYCL, float>(NDArray array, int64_t index);
template double IndexSelect<kDGLSYCL, double>(NDArray array, int64_t index);

///////////////////////////// Host launcher: IndexScatterGPUToCPU /////////////////////////////

template <typename DType, typename IdType>
void IndexScatterGPUToCPU(NDArray dest, IdArray index, NDArray source) {
  const int64_t arr_len = dest->shape[0];
  const int64_t len = index->shape[0];
  int64_t num_feat = 1;

  DType* dest_data = static_cast<DType*>(dest->data);
  const DType* source_data = static_cast<DType*>(source->data);
  const IdType* idx_data = static_cast<IdType*>(index->data);

  for (int d = 1; d < source->ndim; ++d) {
    num_feat *= source->shape[d];
  }

  if (len == 0) return;

  auto& queue = runtime::getCurrentSYCLQueue();
  if (num_feat == 1) {
    const int nt = FindNumThreads(len);
    const int nb = (len + nt - 1) / nt;
    SYCL_KERNEL_CALL(
        (IndexScatterSingleKernel<DType, IdType>), nb, nt, 0, queue,
        source_data, idx_data, len, arr_len, dest_data, item);
  } else {
    size_t block_x = 256;
    size_t block_y = 1;
    while (block_x >= static_cast<size_t>(2 * num_feat)) {
      block_x /= 2;
      block_y *= 2;
    }
    const size_t grid = (len + block_y - 1) / block_y;
    if (grid > 0 && block_x * block_y > 0) {
      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<IndexScatterMultiKernel<DType, IdType>>(
            sycl::nd_range<2>(
                sycl::range<2>(grid * block_y, block_x),
                sycl::range<2>(block_y, block_x)),
            [=](sycl::nd_item<2> item) {
              IndexScatterMultiKernel<DType, IdType>(
                  source_data, num_feat, idx_data, len, arr_len, dest_data,
                  item);
            });
      });
    }
  }
}

template void IndexScatterGPUToCPU<int8_t, int32_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int8_t, int64_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int16_t, int32_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int16_t, int64_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int32_t, int32_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int32_t, int64_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int64_t, int32_t>(NDArray, IdArray, NDArray);
template void IndexScatterGPUToCPU<int64_t, int64_t>(NDArray, IdArray, NDArray);

}  // namespace impl
}  // namespace aten
}  // namespace dgl