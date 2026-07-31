/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/gather_mm.cpp
 * @brief GatherMM SYCL implementation.
 */

#include <dgl/array.h>

#include <algorithm>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {
using namespace sycl;
namespace aten {

namespace {

template <typename Idx, typename DType>
void GatherMMScatterKernel(
    const DType* __restrict__ A, const DType* __restrict__ B,
    DType* __restrict__ C, const Idx* __restrict__ idx_a,
    const Idx* __restrict__ idx_b, const Idx* __restrict__ idx_c,
    const int64_t num_rows, const int64_t in_len, const int64_t out_len,
    sycl::nd_item<1> item) {
  unsigned int tId = item.get_local_id(0);
  unsigned int laneId = tId & 31;
  unsigned int gId = item.get_global_id(0);
  unsigned int warpId = gId >> 5;
  unsigned int row = warpId;
  if (row < num_rows) {
    const unsigned int local_row =
        row & 3;
    const Idx cur_rowA = (idx_a) ? idx_a[row] : static_cast<Idx>(row);
    const Idx cur_rowB = (idx_b) ? idx_b[row] : static_cast<Idx>(row);
    const Idx cur_rowC = (idx_c) ? idx_c[row] : static_cast<Idx>(row);
    const Idx B_offset = cur_rowB * in_len * out_len;
    const int sh_a_tile = 64;

    DType* sh_A = sycl::ext::oneapi::group_local_memory_for_overwrite<DType[4 * 64]>(item.get_group());
    int a_tile = sh_a_tile;
    for (unsigned int k_start = 0; k_start < in_len; k_start += 64) {
      if ((in_len - k_start) < a_tile) a_tile = in_len - k_start;
      for (unsigned int l = laneId; l < a_tile; l += 32)
        sh_A[local_row * sh_a_tile + l] = A[cur_rowA * in_len + (k_start + l)];
      sycl::group_barrier(item.get_sub_group());

      for (unsigned int outloop = 0; outloop < out_len; outloop += 32) {
        DType out_reg = static_cast<DType>(0.0f);
        const unsigned int l = laneId;
        if (l < out_len) {
          for (unsigned int i = 0; i < a_tile; i++) {
            const DType a_val = sh_A[local_row * sh_a_tile + i];
            out_reg +=
                a_val * B[B_offset + ((i + k_start) * out_len + (outloop + l))];
          }
          if (idx_c) {
            auto ref = sycl::atomic_ref<
                DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
                sycl::access::address_space::global_space>(
                C[cur_rowC * out_len + (outloop + l)]);
            ref += out_reg;
          } else {
            C[cur_rowC * out_len + (outloop + l)] += out_reg;
          }
        }
      }
    }
  }
}

template <typename Idx, typename DType>
void GatherMMScatterKernel2(
    const DType* __restrict__ A, const DType* __restrict__ B,
    DType* __restrict__ C, const Idx* __restrict__ idx_a,
    const Idx* __restrict__ idx_b, const Idx* __restrict__ idx_c,
    const int64_t num_rows, const int64_t in_len, const int64_t out_len,
    sycl::nd_item<1> item) {
  unsigned int tId = item.get_local_id(0);
  unsigned int laneId = tId & 31;
  unsigned int gId = item.get_global_id(0);
  unsigned int warpId = gId >> 5;
  unsigned int row = warpId;
  if (row < num_rows) {
    const unsigned int local_row =
        row & 3;
    const Idx row_a = (idx_a) ? idx_a[row] : static_cast<Idx>(row);
    const Idx row_b = (idx_b) ? idx_b[row] : static_cast<Idx>(row);
    const Idx row_c = (idx_c) ? idx_c[row] : static_cast<Idx>(row);
    const Idx C_offset = row_c * in_len * out_len;
    const int sh_a_tile = 64;

    DType* sh_A = sycl::ext::oneapi::group_local_memory_for_overwrite<DType[4 * 64]>(item.get_group());
    int a_tile = sh_a_tile;
    for (unsigned int k_start = 0; k_start < in_len; k_start += 64) {
      if ((in_len - k_start) < a_tile) a_tile = in_len - k_start;
      for (unsigned int l = laneId; l < a_tile; l += 32)
        sh_A[local_row * sh_a_tile + l] = A[row_a * in_len + (k_start + l)];
      sycl::group_barrier(item.get_sub_group());

      for (unsigned int outloop = 0; outloop < out_len; outloop += 32) {
        DType out_reg = static_cast<DType>(0.0f);
        const unsigned int l = laneId;
        if (l < out_len) {
          const DType b_val = B[row_b * out_len + (outloop + l)];
          for (unsigned int i = 0; i < a_tile; i++) {
            const DType a_val = sh_A[local_row * sh_a_tile + i];
            const Idx C_idx =
                C_offset + ((i + k_start) * out_len + (outloop + l));
            auto ref = sycl::atomic_ref<
                DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
                sycl::access::address_space::global_space>(C[C_idx]);
            ref += a_val * b_val;
          }
        }
      }
    }
  }
}

template <typename Idx, typename DType>
void GatherMM_Impl(
    const DType* A_data, const DType* B_data, DType* C_data,
    const Idx* idx_a_data, const Idx* idx_b_data, const Idx* idx_c_data,
    int64_t tot_num_rows, int64_t in_len, int64_t out_len,
    sycl::queue& stream) {
  const int ntx = 128;
  const int warp_size = 32;
  const int nbx = ((tot_num_rows * warp_size + ntx - 1) / ntx);

  if (idx_c_data) {
    stream.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<GatherMMScatterKernel2<Idx, DType>>(
          sycl::nd_range<1>(sycl::range<1>(nbx * ntx), sycl::range<1>(ntx)),
          [=](sycl::nd_item<1> item) {
            GatherMMScatterKernel2<Idx, DType>(
                A_data, B_data, C_data, idx_a_data, idx_b_data, idx_c_data,
                tot_num_rows, in_len, out_len, item);
          });
    });
  } else {
    stream.submit([&](sycl::handler& cgh) {
      cgh.parallel_for<GatherMMScatterKernel<Idx, DType>>(
          sycl::nd_range<1>(sycl::range<1>(nbx * ntx), sycl::range<1>(ntx)),
          [=](sycl::nd_item<1> item) {
            GatherMMScatterKernel<Idx, DType>(
                A_data, B_data, C_data, idx_a_data, idx_b_data, idx_c_data,
                tot_num_rows, in_len, out_len, item);
          });
    });
  }
}

}  // namespace

template <int XPU, typename IdType, typename DType>
void GatherMM(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b) {
  auto& stream = runtime::getCurrentSYCLQueue();
  int64_t out_len = B->shape[2];
  int64_t in_len = A->shape[1];
  int64_t tot_num_rows = A->shape[0];
  GatherMM_Impl<IdType, DType>(
      A.Ptr<DType>(), B.Ptr<DType>(), C.Ptr<DType>(),
      idx_a.Ptr<IdType>(), idx_b.Ptr<IdType>(), nullptr,
      tot_num_rows, in_len, out_len, stream);
}

template <int XPU, typename IdType, typename DType>
void GatherMMScatter(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b, const NDArray idx_c) {
  auto& stream = runtime::getCurrentSYCLQueue();
  const IdType* idx_c_data = idx_c.Ptr<IdType>();
  int64_t out_len = (B->ndim == 2) ? B->shape[1] : B->shape[2];
  int64_t in_len = A->shape[1];
  int64_t tot_num_rows = A->shape[0];

  if (B->ndim == 3) {
    GatherMM_Impl<IdType, DType>(
        A.Ptr<DType>(), B.Ptr<DType>(), C.Ptr<DType>(),
        idx_a.Ptr<IdType>(), idx_b.Ptr<IdType>(), idx_c_data,
        tot_num_rows, in_len, out_len, stream);
  } else {
    GatherMM_Impl<IdType, DType>(
        A.Ptr<DType>(), B.Ptr<DType>(), C.Ptr<DType>(),
        idx_a.Ptr<IdType>(), idx_b.Ptr<IdType>(), idx_c_data,
        tot_num_rows, in_len, out_len, stream);
  }
}

template void GatherMM<kDGLSYCL, int32_t, float>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b);
template void GatherMM<kDGLSYCL, int64_t, float>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b);
template void GatherMM<kDGLSYCL, int32_t, double>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b);
template void GatherMM<kDGLSYCL, int64_t, double>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b);

template void GatherMMScatter<kDGLSYCL, int32_t, float>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b, const NDArray idx_c);
template void GatherMMScatter<kDGLSYCL, int64_t, float>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b, const NDArray idx_c);
template void GatherMMScatter<kDGLSYCL, int32_t, double>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b, const NDArray idx_c);
template void GatherMMScatter<kDGLSYCL, int64_t, double>(
    const NDArray A, const NDArray B, NDArray C, const NDArray idx_a,
    const NDArray idx_b, const NDArray idx_c);

}  // namespace aten
}  // namespace dgl