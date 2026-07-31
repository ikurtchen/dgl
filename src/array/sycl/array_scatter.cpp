/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/array_scatter.cpp
 * @brief Array scatter SYCL implementation
 */
#include <dgl/array.h>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {
using runtime::NDArray;
namespace aten {
namespace sycl {

template <typename DType, typename IdType>
void _ScatterKernel(
    const IdType* index, const DType* value, int64_t length, DType* out,
    sycl::nd_item<1> item) {
  IdType tx = item.get_global_id(0);
  IdType stride_x = item.get_global_range(0);
  while (tx < length) {
    out[index[tx]] = value[tx];
    tx += stride_x;
  }
}

template <typename DType, typename IdType>
void Scatter_(IdArray index, NDArray value, NDArray out) {
  const int64_t len = index->shape[0];
  const IdType* idx = index.Ptr<IdType>();
  const DType* val = value.Ptr<DType>();
  DType* outd = out.Ptr<DType>();

  auto& queue = runtime::getCurrentSYCLQueue();
  const int nt = dgl::sycl::FindNumThreads(len);
  const int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_ScatterKernel<DType, IdType>), nb, nt, 0, queue, idx, val, len, outd,
      item);
}

template void Scatter_<int32_t, int32_t>(IdArray, NDArray, NDArray);
template void Scatter_<int64_t, int32_t>(IdArray, NDArray, NDArray);
template void Scatter_<float, int32_t>(IdArray, NDArray, NDArray);
template void Scatter_<double, int32_t>(IdArray, NDArray, NDArray);
template void Scatter_<int32_t, int64_t>(IdArray, NDArray, NDArray);
template void Scatter_<int64_t, int64_t>(IdArray, NDArray, NDArray);
template void Scatter_<float, int64_t>(IdArray, NDArray, NDArray);
template void Scatter_<double, int64_t>(IdArray, NDArray, NDArray);

}  // namespace sycl
}  // namespace aten
}  // namespace dgl