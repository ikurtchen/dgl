/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/negative_sampling.cpp
 * @brief negative sampling
 */

#include <dgl/array.h>
#include <dgl/array_iterator.h>
#include <dgl/random.h>

#include <algorithm>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

using namespace dgl::runtime;

namespace dgl {
namespace aten {
namespace impl {

namespace {

template <typename IdType>
void _GlobalUniformNegativeSamplingKernel(
    const IdType* __restrict__ indptr, const IdType* __restrict__ indices,
    IdType* __restrict__ row, IdType* __restrict__ col, int64_t num_row,
    int64_t num_col, int64_t num_samples, int num_trials,
    bool exclude_self_loops, int32_t random_seed, sycl::nd_item<1> item) {
  int64_t tx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  const int stride_x = item.get_group_range(0) * item.get_local_range(0);

  uint64_t pcg_state =
      random_seed * item.get_group_range(0) + item.get_group(0) + item.get_local_id(0);

  while (tx < num_samples) {
    for (int i = 0; i < num_trials; ++i) {
      pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t x1 = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      uint32_t r1 = pcg_state >> 59u;
      uint32_t rnd1 = (x1 >> r1) | (x1 << ((-r1) & 31));
      pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t x2 = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      uint32_t r2 = pcg_state >> 59u;
      uint32_t rnd2 = (x2 >> r2) | (x2 << ((-r2) & 31));

      uint64_t y_hi = static_cast<uint64_t>(rnd1) >> 16;
      uint64_t y_lo = static_cast<uint64_t>(rnd1) & 0xFFFF;
      uint64_t z = static_cast<uint64_t>(rnd2);

      pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t x3 = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      uint32_t r3 = pcg_state >> 59u;
      uint32_t rnd3 = (x3 >> r3) | (x3 << ((-r3) & 31));
      uint64_t w = static_cast<uint64_t>(rnd3);

      int64_t u = static_cast<int64_t>(((y_lo << 32ULL) | z) % num_row);
      int64_t v = static_cast<int64_t>(((y_hi << 32ULL) | w) % num_col);

      if (exclude_self_loops && (u == v)) continue;

      int64_t b = indptr[u], e = indptr[u + 1] - 1;
      bool found = false;
      while (b <= e) {
        int64_t m = (b + e) / 2;
        if (indices[m] == v) {
          found = true;
          break;
        } else if (indices[m] < v) {
          b = m + 1;
        } else {
          e = m - 1;
        }
      }

      if (!found) {
        row[tx] = u;
        col[tx] = v;
        break;
      }
    }

    tx += stride_x;
  }
}

};  // namespace

template <DGLDeviceType XPU, typename IdType>
std::pair<IdArray, IdArray> CSRGlobalUniformNegativeSampling(
    const CSRMatrix& csr, int64_t num_samples, int num_trials,
    bool exclude_self_loops, bool replace, double redundancy) {
  auto ctx = csr.indptr->ctx;
  auto dtype = csr.indptr->dtype;
  const int64_t num_row = csr.num_rows;
  const int64_t num_col = csr.num_cols;
  const int64_t num_actual_samples =
      static_cast<int64_t>(num_samples * (1 + redundancy));
  IdArray row = Full<IdType>(-1, num_actual_samples, ctx);
  IdArray col = Full<IdType>(-1, num_actual_samples, ctx);
  IdArray out_row = IdArray::Empty({num_actual_samples}, dtype, ctx);
  IdArray out_col = IdArray::Empty({num_actual_samples}, dtype, ctx);
  IdType* row_data = row.Ptr<IdType>();
  IdType* col_data = col.Ptr<IdType>();
  IdType* out_row_data = out_row.Ptr<IdType>();
  IdType* out_col_data = out_col.Ptr<IdType>();
  auto device = runtime::DeviceAPI::Get(ctx);
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = FindNumThreads(num_actual_samples);
  int nb = (num_actual_samples + nt - 1) / nt;
  std::pair<IdArray, IdArray> result;
  int64_t num_out;

  SYCL_KERNEL_CALL(
      _GlobalUniformNegativeSamplingKernel, nb, nt, 0, queue,
      csr.indptr.Ptr<IdType>(), csr.indices.Ptr<IdType>(), row_data, col_data,
      num_row, num_col, num_actual_samples, num_trials, exclude_self_loops,
      RandomEngine::ThreadLocal()->RandInt32(), item);

  std::vector<IdType> host_row(num_actual_samples);
  std::vector<IdType> host_col(num_actual_samples);
  device->CopyDataFromTo(
      row_data, 0, host_row.data(), 0, num_actual_samples * sizeof(IdType), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<IdType>::dtype);
  device->CopyDataFromTo(
      col_data, 0, host_col.data(), 0, num_actual_samples * sizeof(IdType), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<IdType>::dtype);
  device->StreamSync(ctx, queue);

  int64_t write_idx = 0;
  for (int64_t i = 0; i < num_actual_samples; i++) {
    if (host_row[i] != static_cast<IdType>(-1)) {
      out_row_data[write_idx] = host_row[i];
      out_col_data[write_idx] = host_col[i];
      write_idx++;
    }
  }
  num_out = write_idx;

  if (!replace) {
    std::vector<std::pair<IdType, IdType>> pairs(num_out);
    for (int64_t i = 0; i < num_out; i++) {
      pairs[i] = {out_row_data[i], out_col_data[i]};
    }

    std::sort(pairs.begin(), pairs.end());
    auto unique_end = std::unique(pairs.begin(), pairs.end());
    num_out = unique_end - pairs.begin();

    IdArray unique_row = IdArray::Empty({num_out}, dtype, ctx);
    IdArray unique_col = IdArray::Empty({num_out}, dtype, ctx);
    IdType* unique_row_data_ptr = unique_row.Ptr<IdType>();
    IdType* unique_col_data_ptr = unique_col.Ptr<IdType>();
    for (int64_t i = 0; i < num_out; i++) {
      unique_row_data_ptr[i] = pairs[i].first;
      unique_col_data_ptr[i] = pairs[i].second;
    }

    num_out = std::min(num_samples, num_out);
    result = {
        unique_row.CreateView({num_out}, dtype),
        unique_col.CreateView({num_out}, dtype)};
  } else {
    num_out = std::min(num_samples, num_out);
    result = {
        out_row.CreateView({num_out}, dtype),
        out_col.CreateView({num_out}, dtype)};
  }

  return result;
}

template std::pair<IdArray, IdArray> CSRGlobalUniformNegativeSampling<
    kDGLSYCL, int32_t>(const CSRMatrix&, int64_t, int, bool, bool, double);
template std::pair<IdArray, IdArray> CSRGlobalUniformNegativeSampling<
    kDGLSYCL, int64_t>(const CSRMatrix&, int64_t, int, bool, bool, double);

};  // namespace impl
};  // namespace aten
};  // namespace dgl