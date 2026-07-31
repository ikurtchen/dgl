/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/sddmm.cpp
 * @brief SDDMM SYCL kernels (migrated from CUDA sddmm.cuh/sddmm.cu).
 */

#include <dgl/array.h>
#include <dgl/bcast.h>
#include "../selector.h"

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

/////////////////////////// Binary operators inside sycl namespace ////////////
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
struct Sub {
  static constexpr bool use_lhs = true;
  static constexpr bool use_rhs = true;
  static DType Call(const DType* lhs, const DType* rhs, int64_t = 1) {
    return lhs[0] - rhs[0];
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
struct Div {
  static constexpr bool use_lhs = true;
  static constexpr bool use_rhs = true;
  static DType Call(const DType* lhs, const DType* rhs, int64_t = 1) {
    return lhs[0] / rhs[0];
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
template <typename DType>
struct Dot {
  static constexpr bool use_lhs = true;
  static constexpr bool use_rhs = true;
  static constexpr bool reduce_last_dim = true;
  static DType Call(const DType* lhs, const DType* rhs, int64_t len = 1) {
    DType rst = static_cast<DType>(0.0f);
    for (int64_t i = 0; i < len; ++i) {
      rst += lhs[i] * rhs[i];
    }
    return rst;
  }
};

}  // namespace binary

/////////////////////////// Reduce (for tree reduction) /////////////////////
namespace reduce {

template <typename Idx, typename DType>
struct Sum {
  static DType zero() { return static_cast<DType>(0); }
};

}  // namespace reduce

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

/////////////////////////// SDDMMCoo Kernel //////////////////////////////

template <
    typename Idx, typename DType, typename BinaryOp, bool UseBcast,
    bool UseIdx, int LhsTarget, int RhsTarget>
struct SDDMMCooTag {
  void operator()(
      const DType* lhs, const DType* rhs, DType* out, const Idx* row,
      const Idx* col, const Idx* edge_map, int64_t N, int64_t M, int64_t E,
      int64_t reduce_size, const int64_t* lhs_off, const int64_t* rhs_off,
      int64_t lhs_len, int64_t rhs_len, int64_t out_len,
      sycl::nd_item<2> item) const {
    Idx ty =
        item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
    const Idx stride_y = item.get_local_range(1) * item.get_group_range(1);
    while (ty < E) {
      const Idx src = _ldg(row + ty);
      const Idx dst = _ldg(col + ty);
      const Idx eid = UseIdx ? _ldg(edge_map + ty) : ty;
      const DType* lhsoff =
          BinaryOp::use_lhs
              ? (lhs + Selector<LhsTarget>::Call(src, eid, dst) * lhs_len)
              : nullptr;
      const DType* rhsoff =
          BinaryOp::use_rhs
              ? (rhs + Selector<RhsTarget>::Call(src, eid, dst) * rhs_len)
              : nullptr;
      DType* outoff = out + eid * out_len;
      int tx =
          item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
      const int stride_x = item.get_local_range(0) * item.get_group_range(0);
      while (tx < out_len) {
        const Idx lhs_add = UseBcast ? lhs_off[tx] : tx;
        const Idx rhs_add = UseBcast ? rhs_off[tx] : tx;
        DType val = BinaryOp::Call(
            lhsoff + lhs_add * reduce_size, rhsoff + rhs_add * reduce_size,
            reduce_size);
        outoff[tx] = val;
        tx += stride_x;
      }
      ty += stride_y;
    }
  }
};

/////////////////////////// SDDMMCooTreeReduce Kernel //////////////////////

template <
    typename Idx, typename DType, bool UseBcast, bool UseIdx, int LhsTarget,
    int RhsTarget>
struct SDDMMCooTreeReduceTag {
  void operator()(
      const DType* lhs, const DType* rhs, DType* out, const Idx* row,
      const Idx* col, const Idx* edge_map, int64_t N, int64_t M, int64_t E,
      int64_t reduce_size, const int64_t* lhs_off, const int64_t* rhs_off,
      int64_t lhs_len, int64_t rhs_len, int64_t out_len,
      sycl::nd_item<2> item) const {
    Idx ty =
        item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);
    if (ty < E) {
      const Idx src = _ldg(row + ty);
      const Idx dst = _ldg(col + ty);
      const Idx eid = UseIdx ? _ldg(edge_map + ty) : ty;
      const DType* lhsoff =
          lhs + Selector<LhsTarget>::Call(src, eid, dst) * lhs_len;
      const DType* rhsoff =
          rhs + Selector<RhsTarget>::Call(src, eid, dst) * rhs_len;
      DType* outoff = out + eid * out_len;
      int tx = item.get_local_id(0);
      for (int i = item.get_group(1); i < out_len;
           i += item.get_group_range(1)) {
        const Idx lhs_add = UseBcast ? _ldg(lhs_off + i) : i;
        const Idx rhs_add = UseBcast ? _ldg(rhs_off + i) : i;
        DType val = reduce::Sum<Idx, DType>::zero();
        for (int j = tx; j < reduce_size; j += 64) {
          val += lhsoff[lhs_add * reduce_size + j] *
                 rhsoff[rhs_add * reduce_size + j];
          if (j + 32 < reduce_size)
            val += lhsoff[lhs_add * reduce_size + j + 32] *
                   rhsoff[rhs_add * reduce_size + j + 32];
        }
        sycl::sub_group sg = item.get_sub_group();
        val = sycl::reduce_over_group(sg, val, sycl::plus<DType>());
        if (tx == 0) outoff[i] = val;
      }
    }
  }
};

/////////////////////////// SDDMMCsr Kernel //////////////////////////////

template <
    typename Idx, typename DType, typename BinaryOp, bool UseBcast,
    bool UseIdx, int LhsTarget, int RhsTarget>
struct SDDMMCsrTag {
  void operator()(
      const DType* lhs, const DType* rhs, DType* out, const Idx* indptr,
      const Idx* indices, const Idx* edge_map, int64_t N, int64_t M, int64_t E,
      int64_t reduce_size, const int64_t* lhs_off, const int64_t* rhs_off,
      int64_t lhs_len, int64_t rhs_len, int64_t out_len,
      sycl::nd_item<2> item) const {
    Idx ty =
        item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
    const Idx stride_y = item.get_local_range(1) * item.get_group_range(1);
    while (ty < E) {
      const Idx src = BinarySearchSrc(indptr, N + 1, ty);
      const Idx dst = _ldg(indices + ty);
      const Idx eid = UseIdx ? _ldg(edge_map + ty) : ty;
      int64_t tx =
          item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
      const int64_t stride_x =
          item.get_local_range(0) * item.get_group_range(0);
      const DType* lhsoff =
          BinaryOp::use_lhs
              ? (lhs + Selector<LhsTarget>::Call(src, eid, dst) * lhs_len)
              : nullptr;
      const DType* rhsoff =
          BinaryOp::use_rhs
              ? (rhs + Selector<RhsTarget>::Call(src, eid, dst) * rhs_len)
              : nullptr;
      DType* outoff = out + eid * out_len;
      while (tx < out_len) {
        const Idx lhs_add = UseBcast ? lhs_off[tx] : tx;
        const Idx rhs_add = UseBcast ? rhs_off[tx] : tx;
        DType val = BinaryOp::Call(
            lhsoff + lhs_add * reduce_size, rhsoff + rhs_add * reduce_size,
            reduce_size);
        outoff[tx] = val;
        tx += stride_x;
      }
      ty += stride_y;
    }
  }

  // Binary search row_offsets to find source node of edge id
  static Idx BinarySearchSrc(const Idx* array, Idx length, Idx eid) {
    Idx lo = 0, hi = length - 1;
    while (lo < hi) {
      Idx mid = (lo + hi) >> 1;
      if (_ldg(array + mid) <= eid) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (_ldg(array + hi) == eid) {
      return hi;
    } else {
      return hi - 1;
    }
  }
};

/////////////////////////// BCAST-IDX-CTX switch macro //////////////////////

#define BCAST_IDX_CTX_SWITCH_SYCL(bcast, edge_map, ctx, lhs_off, rhs_off, ...) \
  do {                                                                         \
    const BcastOff& _info = (bcast);                                           \
    if (!_info.use_bcast) {                                                    \
      constexpr bool UseBcast_ = false;                                        \
      if ((edge_map)) {                                                        \
        constexpr bool UseIdx_ = true;                                         \
        { __VA_ARGS__ }                                                        \
      } else {                                                                 \
        constexpr bool UseIdx_ = false;                                        \
        { __VA_ARGS__ }                                                        \
      }                                                                        \
    } else {                                                                   \
      constexpr bool UseBcast_ = true;                                         \
      const DGLContext _ctx = (ctx);                                           \
      auto* _device = runtime::DeviceAPI::Get(_ctx);                           \
      (lhs_off) = static_cast<int64_t*>(_device->AllocWorkspace(               \
          _ctx, sizeof(int64_t) * _info.lhs_offset.size()));                   \
      _device->CopyDataFromTo(                                                 \
          _info.lhs_offset.data(), 0, (lhs_off), 0,                            \
          sizeof(int64_t) * _info.lhs_offset.size(),                           \
          DGLContext{kDGLCPU, 0}, _ctx,                                        \
          DGLDataTypeTraits<int64_t>::dtype);                                  \
      (rhs_off) = static_cast<int64_t*>(_device->AllocWorkspace(               \
          _ctx, sizeof(int64_t) * _info.rhs_offset.size()));                   \
      _device->CopyDataFromTo(                                                 \
          _info.rhs_offset.data(), 0, (rhs_off), 0,                            \
          sizeof(int64_t) * _info.rhs_offset.size(),                           \
          DGLContext{kDGLCPU, 0}, _ctx,                                        \
          DGLDataTypeTraits<int64_t>::dtype);                                  \
      if ((edge_map)) {                                                        \
        constexpr bool UseIdx_ = true;                                         \
        { __VA_ARGS__ }                                                        \
      } else {                                                                 \
        constexpr bool UseIdx_ = false;                                        \
        { __VA_ARGS__ }                                                        \
      }                                                                        \
      _device->FreeWorkspace(_ctx, (lhs_off));                                 \
      _device->FreeWorkspace(_ctx, (rhs_off));                                 \
    }                                                                          \
  } while (0)

/////////////////////////// SWITCH_RHS / SWITCH_TARGET macros //////////////////

#define SWITCH_RHS_SYCL(rhs_target, RhsTarget, ...)       \
  do {                                                    \
    if ((rhs_target) == 0) {                              \
      constexpr int RhsTarget = 0;                        \
      { __VA_ARGS__ }                                     \
    } else if ((rhs_target) == 1) {                       \
      constexpr int RhsTarget = 1;                        \
      { __VA_ARGS__ }                                     \
    } else if ((rhs_target) == 2) {                       \
      constexpr int RhsTarget = 2;                        \
      { __VA_ARGS__ }                                     \
    } else {                                              \
      LOG(INFO) << "Invalid rhs target: " << (rhs_target); \
    }                                                     \
  } while (0)

#define SWITCH_TARGET_SYCL(lhs_target, rhs_target, LhsTarget, RhsTarget, ...) \
  do {                                                                        \
    if ((lhs_target) == 0) {                                                  \
      constexpr int LhsTarget = 0;                                            \
      SWITCH_RHS_SYCL(rhs_target, RhsTarget, __VA_ARGS__);                    \
    } else if ((lhs_target) == 1) {                                           \
      constexpr int LhsTarget = 1;                                            \
      SWITCH_RHS_SYCL(rhs_target, RhsTarget, __VA_ARGS__);                    \
    } else if ((lhs_target) == 2) {                                           \
      constexpr int LhsTarget = 2;                                            \
      SWITCH_RHS_SYCL(rhs_target, RhsTarget, __VA_ARGS__);                    \
    } else {                                                                  \
      LOG(INFO) << "Invalid lhs target: " << (lhs_target);                    \
    }                                                                         \
  } while (0)

/////////////////////////// SDDMMCoo host launcher //////////////////////////

template <
    typename Idx, typename DType, typename Op, int LhsTarget, int RhsTarget>
void SDDMMCoo(
    const BcastOff& bcast, const COOMatrix& coo, NDArray lhs, NDArray rhs,
    NDArray out) {
  const Idx* row = coo.row.Ptr<Idx>();
  const Idx* col = coo.col.Ptr<Idx>();
  const Idx* edge_map = coo.data.Ptr<Idx>();
  const DType* lhs_data = lhs.Ptr<DType>();
  const DType* rhs_data = rhs.Ptr<DType>();
  DType* out_data = out.Ptr<DType>();
  auto& queue = runtime::getCurrentSYCLQueue();

  int64_t *lhs_off = nullptr, *rhs_off = nullptr;
  int64_t len = bcast.out_len, lhs_len = bcast.lhs_len, rhs_len = bcast.rhs_len;
  int64_t reduce_dim = bcast.reduce_size;

  const int64_t nnz = coo.row->shape[0];
  const bool use_idx = !IsNullArray(coo.data);

  if (Op::reduce_last_dim && reduce_dim >= 32) {
    const int ntx = 32;
    const int nty = 8;
    const int nbx = (nnz + nty - 1) / nty;
    const int nby = dgl::sycl::FindNumBlocks(len);
    BCAST_IDX_CTX_SWITCH_SYCL(
        bcast, use_idx, out->ctx, lhs_off, rhs_off, {
          using KernelTag = SDDMMCooTreeReduceTag<
              Idx, DType, UseBcast_, UseIdx_, LhsTarget, RhsTarget>;
          SYCL_KERNEL_CALL_2D(
              KernelTag, nbx, nby, ntx, nty, queue, lhs_data, rhs_data,
              out_data, row, col, edge_map, coo.num_rows, coo.num_cols, nnz,
              reduce_dim, lhs_off, rhs_off, lhs_len, rhs_len, len);
        });
  } else {
    const int ntx = dgl::sycl::FindNumThreads(len);
    const int nty = dgl::sycl::SYCL_MAX_NUM_THREADS / ntx;
    const int nbx = (len + ntx - 1) / ntx;
    const int nby = dgl::sycl::FindNumBlocks((nnz + nty - 1) / nty);
    BCAST_IDX_CTX_SWITCH_SYCL(
        bcast, use_idx, out->ctx, lhs_off, rhs_off, {
          using KernelTag = SDDMMCooTag<
              Idx, DType, Op, UseBcast_, UseIdx_, LhsTarget, RhsTarget>;
          SYCL_KERNEL_CALL_2D(
              KernelTag, nbx, nby, ntx, nty, queue, lhs_data, rhs_data,
              out_data, row, col, edge_map, coo.num_rows, coo.num_cols, nnz,
              reduce_dim, lhs_off, rhs_off, lhs_len, rhs_len, len);
        });
  }
}

/////////////////////////// SDDMMCsr host launcher //////////////////////////

template <
    typename Idx, typename DType, typename Op, int LhsTarget, int RhsTarget>
void SDDMMCsr(
    const BcastOff& bcast, const CSRMatrix& csr, NDArray lhs, NDArray rhs,
    NDArray out) {
  const Idx* indptr = csr.indptr.Ptr<Idx>();
  const Idx* indices = csr.indices.Ptr<Idx>();
  const Idx* edge_map = csr.data.Ptr<Idx>();
  const DType* lhs_data = lhs.Ptr<DType>();
  const DType* rhs_data = rhs.Ptr<DType>();
  DType* out_data = out.Ptr<DType>();
  auto& queue = runtime::getCurrentSYCLQueue();
  int64_t N = csr.num_rows, M = csr.num_cols, E = csr.indices->shape[0];

  int64_t *lhs_off = nullptr, *rhs_off = nullptr;
  int64_t len = bcast.out_len, lhs_len = bcast.lhs_len, rhs_len = bcast.rhs_len;
  int64_t reduce_dim = bcast.reduce_size;

  const int ntx = dgl::sycl::FindNumThreads(len);
  const int nty = dgl::sycl::SYCL_MAX_NUM_THREADS / ntx;
  const int nbx = (len + ntx - 1) / ntx;
  const int nby = dgl::sycl::FindNumBlocks((E + nty - 1) / nty);
  const bool use_idx = !IsNullArray(csr.data);

  BCAST_IDX_CTX_SWITCH_SYCL(
      bcast, use_idx, out->ctx, lhs_off, rhs_off, {
        using KernelTag = SDDMMCsrTag<
            Idx, DType, Op, UseBcast_, UseIdx_, LhsTarget, RhsTarget>;
        SYCL_KERNEL_CALL_2D(
            KernelTag, nbx, nby, ntx, nty, queue, lhs_data, rhs_data, out_data,
            indptr, indices, edge_map, N, M, E, reduce_dim, lhs_off, rhs_off,
            lhs_len, rhs_len, len);
      });
}

}  // namespace sycl
}  // namespace aten
}  // namespace dgl