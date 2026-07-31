/**
 *  Copyright (c) 2024 by Contributors
 * @file geometry/sycl/geometry_op_impl.cpp
 * @brief Geometry operator SYCL implementation
 */
#include <dgl/array.h>

#include "../../c_api_common.h"
#include "../../runtime/sycl/sycl_common.h"
#include "../geometry_op.h"

#define THREADS 1024

namespace dgl {
namespace geometry {
namespace impl {

template <typename FloatType, typename IdType>
void fps_kernel(
    const FloatType* array_data, const int64_t batch_size,
    const int64_t sample_points, const int64_t point_in_batch,
    const int64_t dim, const IdType* start_idx, FloatType* dist_data,
    IdType* ret_data, sycl::nd_item<1> item) {
  const int64_t thread_idx = item.get_local_id(0);
  const int64_t batch_idx = item.get_group(0);

  const int64_t array_start = point_in_batch * batch_idx;
  const int64_t ret_start = sample_points * batch_idx;

  sycl::local_accessor<FloatType, 1> dist_max_ht(sycl::range<1>(THREADS), item.get_local_group());
  sycl::local_accessor<int64_t, 1> dist_argmax_ht(sycl::range<1>(THREADS), item.get_local_group());

  if (thread_idx == 0) {
    ret_data[ret_start] = static_cast<IdType>(start_idx[batch_idx]);
  }

  for (auto i = 0; i < sample_points - 1; i++) {
    item.barrier(sycl::access::fence_space::local_space);

    int64_t sample_idx = static_cast<int64_t>(ret_data[ret_start + i]);
    dist_argmax_ht[thread_idx] = 0;
    dist_max_ht[thread_idx] = static_cast<FloatType>(-1.);

    for (auto j = thread_idx; j < point_in_batch; j += THREADS) {
      FloatType one_dist = static_cast<FloatType>(0.);
      for (auto d = 0; d < dim; d++) {
        FloatType tmp = array_data[(array_start + j) * dim + d] -
                        array_data[(array_start + sample_idx) * dim + d];
        one_dist += tmp * tmp;
      }

      if (i == 0 || dist_data[array_start + j] > one_dist) {
        dist_data[array_start + j] = one_dist;
      }

      if (dist_data[array_start + j] > dist_max_ht[thread_idx]) {
        dist_argmax_ht[thread_idx] = j;
        dist_max_ht[thread_idx] = dist_data[array_start + j];
      }
    }

    item.barrier(sycl::access::fence_space::local_space);

    if (thread_idx == 0) {
      FloatType best = dist_max_ht[0];
      int64_t best_idx = dist_argmax_ht[0];
      for (auto j = 1; j < THREADS; j++) {
        if (dist_max_ht[j] > best) {
          best = dist_max_ht[j];
          best_idx = dist_argmax_ht[j];
        }
      }
      ret_data[ret_start + i + 1] = static_cast<IdType>(best_idx);
    }
  }
}

template <DGLDeviceType XPU, typename FloatType, typename IdType>
void FarthestPointSampler(
    NDArray array, int64_t batch_size, int64_t sample_points, NDArray dist,
    IdArray start_idx, IdArray result) {
  auto& queue = runtime::getCurrentSYCLQueue();

  const FloatType* array_data = static_cast<FloatType*>(array->data);

  const int64_t point_in_batch = array->shape[0] / batch_size;
  const int64_t dim = array->shape[1];

  IdType* ret_data = static_cast<IdType*>(result->data);

  FloatType* dist_data = static_cast<FloatType*>(dist->data);

  IdType* start_idx_data = static_cast<IdType*>(start_idx->data);
  auto device = runtime::DeviceAPI::Get(array->ctx);
  device->SetDevice(array->ctx);

  SYCL_KERNEL_CALL(
      fps_kernel, batch_size, THREADS, 0, queue, array_data, batch_size,
      sample_points, point_in_batch, dim, start_idx_data, dist_data, ret_data, item);
}

template void FarthestPointSampler<kDGLSYCL, float, int32_t>(
    NDArray array, int64_t batch_size, int64_t sample_points, NDArray dist,
    IdArray start_idx, IdArray result);
template void FarthestPointSampler<kDGLSYCL, float, int64_t>(
    NDArray array, int64_t batch_size, int64_t sample_points, NDArray dist,
    IdArray start_idx, IdArray result);
template void FarthestPointSampler<kDGLSYCL, double, int32_t>(
    NDArray array, int64_t batch_size, int64_t sample_points, NDArray dist,
    IdArray start_idx, IdArray result);
template void FarthestPointSampler<kDGLSYCL, double, int64_t>(
    NDArray array, int64_t batch_size, int64_t sample_points, NDArray dist,
    IdArray start_idx, IdArray result);

}  // namespace impl
}  // namespace geometry
}  // namespace dgl