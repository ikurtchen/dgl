/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/utils_kernels.cpp
 * @brief SYCL kernel implementations for utility functions.
 */

#include <dgl/runtime/c_runtime_api.h>
#include <dgl/runtime/device_api.h>
#include <dgl/runtime/ndarray.h>
#include <dmlc/logging.h>

#include <sycl/sycl.hpp>
#include <type_traits>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {
namespace sycl {

template <typename DType>
void _FillKernel(DType* ptr, size_t length, DType val, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < static_cast<int>(length)) {
    ptr[tx] = val;
    tx += stride_x;
  }
}

template <typename DType>
void _Fill(DType* ptr, size_t length, DType val) {
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(static_cast<int>(length));
  int nb = (static_cast<int>(length) + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_FillKernel<DType>), nb, nt, 0, queue, ptr, length, val, item);
}

template void _Fill<int32_t>(int32_t* ptr, size_t length, int32_t val);
template void _Fill<int64_t>(int64_t* ptr, size_t length, int64_t val);
template void _Fill<uint32_t>(uint32_t* ptr, size_t length, uint32_t val);
template void _Fill<uint64_t>(uint64_t* ptr, size_t length, uint64_t val);
template void _Fill<float>(float* ptr, size_t length, float val);
template void _Fill<double>(double* ptr, size_t length, double val);
template void _Fill<int8_t>(int8_t* ptr, size_t length, int8_t val);
template void _Fill<int16_t>(int16_t* ptr, size_t length, int16_t val);

template <typename IdType, typename DType>
void _LinearSearchKernel(
    const IdType* indptr, const IdType* indices, const IdType* data,
    const IdType* row, const IdType* col, int64_t row_stride,
    int64_t col_stride, int64_t length, const DType* weights, DType filler,
    DType* out, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < static_cast<int>(length)) {
    int rpos = tx * row_stride, cpos = tx * col_stride;
    IdType v = -1;
    const IdType r = row[rpos], c = col[cpos];
    for (IdType i = indptr[r]; i < indptr[r + 1]; ++i) {
      if (indices[i] == c) {
        v = data ? data[i] : i;
        break;
      }
    }
    if (v == -1) {
      out[tx] = filler;
    } else {
      using LongLong = long long;  // NOLINT
      out[tx] = weights ? weights[v] : DType(LongLong(v));
    }
    tx += stride_x;
  }
}

template void _LinearSearchKernel<int32_t, int32_t>(
    const int32_t* indptr, const int32_t* indices, const int32_t* data,
    const int32_t* row, const int32_t* col, int64_t row_stride,
    int64_t col_stride, int64_t length, const int32_t* weights, int32_t filler,
    int32_t* out, sycl::nd_item<1> item);
template void _LinearSearchKernel<int64_t, int32_t>(
    const int64_t* indptr, const int64_t* indices, const int64_t* data,
    const int64_t* row, const int64_t* col, int64_t row_stride,
    int64_t col_stride, int64_t length, const int32_t* weights, int32_t filler,
    int32_t* out, sycl::nd_item<1> item);
template void _LinearSearchKernel<int32_t, int64_t>(
    const int32_t* indptr, const int32_t* indices, const int32_t* data,
    const int32_t* row, const int32_t* col, int64_t row_stride,
    int64_t col_stride, int64_t length, const int64_t* weights, int64_t filler,
    int64_t* out, sycl::nd_item<1> item);
template void _LinearSearchKernel<int64_t, int64_t>(
    const int64_t* indptr, const int64_t* indices, const int64_t* data,
    const int64_t* row, const int64_t* col, int64_t row_stride,
    int64_t col_stride, int64_t length, const int64_t* weights, int64_t filler,
    int64_t* out, sycl::nd_item<1> item);

}  // namespace sycl
}  // namespace dgl