/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/sycl_utils.h
 * @brief Utilities for SYCL kernels.
 */
#ifndef DGL_ARRAY_SYCL_UTILS_H_
#define DGL_ARRAY_SYCL_UTILS_H_

#include <dgl/runtime/c_runtime_api.h>
#include <dgl/runtime/device_api.h>
#include <dgl/runtime/ndarray.h>
#include <dmlc/logging.h>

#include <sycl/sycl.hpp>
#include <type_traits>

#include "../../runtime/sycl/sycl_common.h"

namespace dgl {
namespace sycl {

constexpr int SYCL_MAX_NUM_THREADS = 256;

inline int FindNumThreads(int dim, int max_nthrs = SYCL_MAX_NUM_THREADS) {
  CHECK_GE(dim, 0);
  if (dim == 0) return 1;
  int ret = max_nthrs;
  while (ret > dim) {
    ret = ret >> 1;
  }
  return ret;
}

template <typename T>
inline int _NumberOfBits(const T& range) {
  if (range <= 1) {
    return 0;
  }

  int bits = 1;
  const auto urange = static_cast<std::make_unsigned_t<T>>(range);
  while (bits < static_cast<int>(sizeof(T) * 8) && (1ull << bits) < urange) {
    ++bits;
  }

  if (bits < static_cast<int>(sizeof(T) * 8)) {
    CHECK_EQ((range - 1) >> bits, 0);
  }
  CHECK_NE((range - 1) >> (bits - 1), 0);

  return bits;
}

inline int FindNumBlocks(int nblks, int max_nblks) {
  CHECK_NE(nblks, 0);
  if (nblks < max_nblks) return nblks;
  return max_nblks;
}

#define SYCL_KERNEL_CALL(kernel, nblks, nthrs, shmem, stream, ...)         \
  {                                                                        \
    if (!dgl::runtime::is_zero((nblks)) && !dgl::runtime::is_zero((nthrs))) { \
      (stream).submit([&](sycl::handler& cgh) {                            \
        cgh.parallel_for<kernel>(                                          \
            sycl::nd_range<1>(sycl::range<1>((nblks) * (nthrs)),           \
                              sycl::range<1>((nthrs))),                    \
            [=](sycl::nd_item<1> item) { kernel(__VA_ARGS__); });          \
      });                                                                  \
    }                                                                      \
  }

template <typename DType>
inline DType GetSYCLScalar(
    runtime::DeviceAPI* device_api, DGLContext ctx, const DType* sycl_ptr) {
  DType result;
  device_api->CopyDataFromTo(
      sycl_ptr, 0, &result, 0, sizeof(result), ctx, DGLContext{kDGLCPU, 0},
      DGLDataTypeTraits<DType>::dtype);
  return result;
}

}  // namespace sycl
}  // namespace dgl

#endif  // DGL_ARRAY_SYCL_UTILS_H_