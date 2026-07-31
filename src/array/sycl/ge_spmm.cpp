/**
 * Copyright (c) 2024 by Contributors
 * @file array/sycl/ge_spmm.cpp
 * @brief GE-SpMM SYCL kernels (migrated from CUDA ge_spmm.cuh).
 */

#include <dgl/array.h>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;

namespace aten {
namespace sycl {

namespace {

template <typename DType>
inline DType _ldg(const DType* addr) {
  return *addr;
}

namespace binary {

template <typename DType>
struct Add {
  static constexpr bool use_lhs = true;
  static constexpr bool use_rhs = true;
  static DType Call(const DType* lhs, const DType* rhs, int64_t = 1) {
    return lhs[0] + rhs[0];
  }
};
template <typename DType>
struct Mul {
  static constexpr bool use_lhs = true;
  static constexpr bool use_rhs = true;
  static DType Call(const DType* lhs, const DType* rhs, int64_t = 1) {
    return lhs[0] * rhs[0];
  }
};
template <typename DType>
struct CopyLhs {
  static constexpr bool use_lhs = true;
  static constexpr bool use_rhs = false;
  static DType Call(const DType* lhs, const DType* rhs, int64_t = 1) {
    return lhs[0];
  }
};
template <typename DType>
struct CopyRhs {
  static constexpr bool use_lhs = false;
  static constexpr bool use_rhs = true;
  static DType Call(const DType* lhs, const DType* rhs, int64_t = 1) {
    return rhs[0];
  }
};

}  // namespace binary
}  // namespace

/////////////////////////// SYCL_KERNEL_CALL_2D helper //////////////////////

#define SYCL_KERNEL_CALL_2D(kernel_type, nbx, nby, ntx, nty, queue, ...)   \
  {                                                                         \
    const int _nbx = (nbx);                                                 \
    const int _nby = (nby);                                                 \
    const int _ntx = (ntx);                                                 \
    const int _nty = (nty);                                                 \
    if (_nbx > 0 && _nby > 0 && _ntx > 0 && _nty > 0) {                    \
      (queue).submit([&](sycl::handler& cgh) {                              \
        cgh.parallel_for(                                                   \
            sycl::nd_range<2>(                                              \
                sycl::range<2>(_nbx * _ntx, _nby * _nty),                  \
                sycl::range<2>(_ntx, _nty)),                                \
            [=](sycl::nd_item<2> item) {                                    \
              kernel_type t;                                                \
              t(__VA_ARGS__);                                               \
            });                                                             \
      });                                                                   \
    }                                                                       \
  }

/////////////////////////// GE-SpMM Kernel //////////////////////////////

template <typename Idx, typename DType, typename BinaryOp>
struct GESpMMTag {
  void operator()(
      const DType* ufeat, const DType* efeat, DType* out,
      const Idx* indptr, const Idx* indices, const int64_t num_rows,
      const int64_t num_cols, const int64_t feat_len,
      sycl::nd_item<2> item) const {
    const Idx rid = item.get_group(0) * item.get_local_range(1) +
                    item.get_local_id(1);
    const Idx fid = (item.get_group(1) * 64) + item.get_local_id(0);

    if (rid < num_rows && fid < feat_len) {
      const Idx low = _ldg(indptr + rid), high = _ldg(indptr + rid + 1);
      DType accum_0 = static_cast<DType>(0), accum_1 = static_cast<DType>(0);

      if (item.get_group(1) != item.get_group_range(1) - 1) {
        for (Idx left = low; left < high; left += 32) {
          if (left + 32 <= high) {
            for (Idx i = 0; i < 32; ++i) {
              const Idx eid = left + i;
              const Idx cid = _ldg(indices + eid);
              const Idx offset = feat_len * cid + fid;
              if (BinaryOp::use_rhs) {
                accum_0 += BinaryOp::Call(ufeat + offset, efeat + eid);
                accum_1 += BinaryOp::Call(ufeat + offset + 32, efeat + eid);
              } else {
                accum_0 += ufeat[offset];
                accum_1 += ufeat[offset + 32];
              }
            }
          } else {
            for (Idx i = 0; left + i < high; ++i) {
              const Idx eid = left + i;
              const Idx cid = _ldg(indices + eid);
              const Idx offset = feat_len * cid + fid;
              if (BinaryOp::use_rhs) {
                accum_0 += BinaryOp::Call(ufeat + offset, efeat + eid);
                accum_1 += BinaryOp::Call(ufeat + offset + 32, efeat + eid);
              } else {
                accum_0 += ufeat[offset];
                accum_1 += ufeat[offset + 32];
              }
            }
          }

          out[feat_len * rid + fid] = accum_0;
          out[feat_len * rid + fid + 32] = accum_1;
        }
      } else {
        const Idx fid_0 = fid < feat_len ? fid : 0,
                  fid_1 = fid + 32 < feat_len ? fid + 32 : 0;
        for (int left = low; left < high; left += 32) {
          if (left + 32 <= high) {
            for (int i = 0; i < 32; ++i) {
              const Idx eid = left + i;
              const Idx cid = _ldg(indices + eid);
              const Idx offset = feat_len * cid;
              if (BinaryOp::use_rhs) {
                accum_0 += BinaryOp::Call(ufeat + offset + fid_0, efeat + eid);
                accum_1 += BinaryOp::Call(ufeat + offset + fid_1, efeat + eid);
              } else {
                accum_0 += ufeat[offset + fid_0];
                accum_1 += ufeat[offset + fid_1];
              }
            }
          } else {
            for (int i = 0; i + left < high; ++i) {
              const Idx eid = left + i;
              const Idx cid = _ldg(indices + eid);
              const Idx offset = feat_len * cid;
              if (BinaryOp::use_rhs) {
                accum_0 += BinaryOp::Call(ufeat + offset + fid_0, efeat + eid);
                accum_1 += BinaryOp::Call(ufeat + offset + fid_1, efeat + eid);
              } else {
                accum_0 += ufeat[offset + fid_0];
                accum_1 += ufeat[offset + fid_1];
              }
            }
          }

          out[feat_len * rid + fid] = accum_0;
          if (fid + 32 < feat_len) out[feat_len * rid + fid + 32] = accum_1;
        }
      }
    }
  }
};

/////////////////////////// GESpMMCsr host launcher //////////////////////

template <typename Idx, typename DType, typename BinaryOp>
void GESpMMCsr(
    const CSRMatrix& csr, NDArray ufeat, NDArray efeat, NDArray out,
    int64_t feat_len) {
  const Idx* indptr = csr.indptr.Ptr<Idx>();
  const Idx* indices = csr.indices.Ptr<Idx>();
  const DType* ufeat_data = ufeat.Ptr<DType>();
  const DType* efeat_data = efeat.Ptr<DType>();
  DType* out_data = out.Ptr<DType>();

  auto& queue = runtime::getCurrentSYCLQueue();

  const int ntx = 32;
  const int nty = 32;
  const int nby = (feat_len + (ntx * 2) - 1) / (ntx * 2);
  const int nbx = (csr.num_rows + nty - 1) / nty;

  using KernelTag = GESpMMTag<Idx, DType, BinaryOp>;
  SYCL_KERNEL_CALL_2D(
      KernelTag, nbx, nby, ntx, nty, queue, ufeat_data, efeat_data, out_data,
      indptr, indices, csr.num_rows, csr.num_cols, feat_len);
}

}  // namespace sycl
}  // namespace aten
}  // namespace dgl