/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/spmm.cpp
 * @brief SPMM SYCL kernels (migrated from CUDA spmm.cuh/spmm.cu).
 */

#include <dgl/array.h>
#include <dgl/bcast.h>

#include <limits>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;

namespace aten {
namespace sycl {

namespace {

template <typename T>
inline T _ldg(const T* addr) {
  return *addr;
}

/////////////////////////// accum_dtype //////////////////////////////////

template <typename T>
struct accum_dtype_sycl {
  typedef float type;
};
template <>
struct accum_dtype_sycl<float> {
  typedef float type;
};
template <>
struct accum_dtype_sycl<double> {
  typedef double type;
};

/////////////////////////// Binary operators //////////////////////////////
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

}  // namespace binary

/////////////////////////// Reduce operators //////////////////////////////
namespace reduce {

template <typename Idx, typename DType, bool Atomic>
struct Sum {
  static constexpr bool require_arg = false;

  static DType zero() { return static_cast<DType>(0); }

  static void Call(
      DType* out_buf, Idx* arg_u, Idx* arg_e, DType val, Idx uid, Idx eid) {
    if (!Atomic) {
      *out_buf += val;
    } else {
      sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          ref(*out_buf);
      ref += val;
    }
  }

  static void Call(DType* out_buf, Idx* arg, DType val, Idx id) {
    if (!Atomic) {
      *out_buf += val;
    } else {
      sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          ref(*out_buf);
      ref += val;
    }
  }

  static void CallArg(
      Idx fid, Idx* arg_u, Idx* arg_e, DType val, DType val_ref, Idx uid,
      Idx eid) {}
};

template <typename Idx, typename DType, bool Atomic>
struct Max {
  static constexpr bool require_arg = true;

  static DType zero() { return -std::numeric_limits<DType>::infinity(); }

  static void Call(
      DType* out_buf, Idx* arg_u, Idx* arg_e, DType val, Idx uid, Idx eid) {
    if (!Atomic) {
      if (*out_buf < val) {
        *out_buf = val;
        *arg_u = uid;
        *arg_e = eid;
      }
    } else {
      sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          ref(*out_buf);
      DType old = ref.load();
      while (old < val && !ref.compare_exchange_strong(old, val)) {
      }
    }
  }

  static void Call(DType* out_buf, Idx* arg, DType val, Idx id) {
    if (!Atomic) {
      if (*out_buf < val) {
        *out_buf = val;
        *arg = id;
      }
    } else {
      sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          ref(*out_buf);
      DType old = ref.load();
      while (old < val && !ref.compare_exchange_strong(old, val)) {
      }
    }
  }

  static void CallArg(
      Idx fid, Idx* arg_u, Idx* arg_e, DType val, DType val_ref, Idx uid,
      Idx eid) {
    if (Atomic) {
      if (val == val_ref) {
        if (arg_u) arg_u[fid] = uid;
        if (arg_e) arg_e[fid] = eid;
      }
    }
  }
};

template <typename Idx, typename DType, bool Atomic>
struct Min {
  static constexpr bool require_arg = true;

  static DType zero() { return std::numeric_limits<DType>::infinity(); }

  static void Call(
      DType* out_buf, Idx* arg_u, Idx* arg_e, DType val, Idx uid, Idx eid) {
    if (!Atomic) {
      if (*out_buf > val) {
        *out_buf = val;
        *arg_u = uid;
        *arg_e = eid;
      }
    } else {
      sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          ref(*out_buf);
      DType old = ref.load();
      while (old > val && !ref.compare_exchange_strong(old, val)) {
      }
    }
  }

  static void Call(DType* out_buf, Idx* arg, DType val, Idx id) {
    if (!Atomic) {
      if (*out_buf > val) {
        *out_buf = val;
        *arg = id;
      }
    } else {
      sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          ref(*out_buf);
      DType old = ref.load();
      while (old > val && !ref.compare_exchange_strong(old, val)) {
      }
    }
  }

  static void CallArg(
      Idx fid, Idx* arg_u, Idx* arg_e, DType val, DType val_ref, Idx uid,
      Idx eid) {
    if (Atomic) {
      if (val == val_ref) {
        if (arg_u) arg_u[fid] = uid;
        if (arg_e) arg_e[fid] = eid;
      }
    }
  }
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

/////////////////////////// _Fill Kernel //////////////////////////////

template <typename DType>
void _FillKernel(DType* ptr, size_t length, DType val, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    ptr[tx] = val;
    tx += stride_x;
  }
}

template <typename DType>
void _Fill(DType* ptr, size_t length, DType val) {
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = dgl::sycl::FindNumThreads(length);
  int nb = (length + nt - 1) / nt;
  SYCL_KERNEL_CALL((_FillKernel<DType>), nb, nt, 0, queue, ptr, length, val);
}

/////////////////////////// Transpose Kernel //////////////////////////////

template <typename DType>
void _TransposeKernel(
    const DType* in, DType* out, int n, int m, sycl::nd_item<1> item) {
  int i = item.get_group(0);
  for (int j = item.get_local_id(0); j < m; j += item.get_local_range(0))
    out[i * m + j] = in[j * n + i];
}

template <typename DType>
void _Transpose(const DType* in, DType* out, int row, int col) {
  auto& queue = runtime::getCurrentSYCLQueue();
  int nt = dgl::sycl::FindNumThreads(row);
  int nb = col;
  SYCL_KERNEL_CALL(
      (_TransposeKernel<DType>), nb, nt, 0, queue, in, out, col, row);
}

/////////////////////////// SpMM COO Kernel //////////////////////////////

template <
    typename Idx, typename DType, typename BinaryOp, typename ReduceOp,
    bool UseBcast, bool UseIdx>
struct SpMMCooTag {
  void operator()(
      const DType* ufeat, const DType* efeat, DType* out, Idx* arg_u,
      Idx* arg_e, const Idx* row, const Idx* col, const Idx* edge_map,
      int64_t N, int64_t M, int64_t E, const int64_t* ubcast_off,
      const int64_t* ebcast_off, int64_t ufeat_len, int64_t efeat_len,
      int64_t out_len, sycl::nd_item<2> item) const {
    Idx ty =
        item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
    const Idx stride_y = item.get_local_range(1) * item.get_group_range(1);
    while (ty < E) {
      const Idx src = _ldg(row + ty);
      const Idx dst = _ldg(col + ty);
      const Idx eid = UseIdx ? _ldg(edge_map + ty) : ty;
      int64_t tx = item.get_group(0) * item.get_local_range(0) +
                   item.get_local_id(0);
      const int64_t stride_x =
          item.get_local_range(0) * item.get_group_range(0);
      const DType* uoff =
          BinaryOp::use_lhs ? (ufeat + src * ufeat_len) : nullptr;
      const DType* eoff =
          BinaryOp::use_rhs ? (efeat + eid * efeat_len) : nullptr;
      DType* outoff = out + dst * out_len;
      while (tx < out_len) {
        const int64_t lhs_add = UseBcast ? ubcast_off[tx] : tx;
        const int64_t rhs_add = UseBcast ? ebcast_off[tx] : tx;
        DType val = BinaryOp::Call(uoff + lhs_add, eoff + rhs_add);
        ReduceOp::Call(
            outoff + tx, (Idx*)nullptr, (Idx*)nullptr, val, src, eid);
        tx += stride_x;
      }
      ty += stride_y;
    }
  }
};

/////////////////////////// ArgSpMM COO Kernel //////////////////////////////

template <
    typename Idx, typename DType, typename BinaryOp, typename ReduceOp,
    bool UseBcast, bool UseIdx>
struct ArgSpMMCooTag {
  void operator()(
      const DType* ufeat, const DType* efeat, DType* out, Idx* arg_u,
      Idx* arg_e, const Idx* row, const Idx* col, const Idx* edge_map,
      int64_t N, int64_t M, int64_t E, const int64_t* ubcast_off,
      const int64_t* ebcast_off, int64_t ufeat_len, int64_t efeat_len,
      int64_t out_len, sycl::nd_item<2> item) const {
    Idx ty =
        item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
    const Idx stride_y = item.get_local_range(1) * item.get_group_range(1);
    while (ty < E) {
      const Idx src = _ldg(row + ty);
      const Idx dst = _ldg(col + ty);
      const Idx eid = UseIdx ? _ldg(edge_map + ty) : ty;
      int64_t tx = item.get_group(0) * item.get_local_range(0) +
                   item.get_local_id(0);
      const int64_t stride_x =
          item.get_local_range(0) * item.get_group_range(0);
      const DType* uoff =
          BinaryOp::use_lhs ? (ufeat + src * ufeat_len) : nullptr;
      const DType* eoff =
          BinaryOp::use_rhs ? (efeat + eid * efeat_len) : nullptr;
      const DType* outoff = out + dst * out_len;
      Idx* arguoff = BinaryOp::use_lhs ? (arg_u + dst * out_len) : nullptr;
      Idx* argeoff = BinaryOp::use_rhs ? (arg_e + dst * out_len) : nullptr;
      while (tx < out_len) {
        int64_t lhs_add = UseBcast ? ubcast_off[tx] : tx;
        int64_t rhs_add = UseBcast ? ebcast_off[tx] : tx;
        DType val = BinaryOp::Call(uoff + lhs_add, eoff + rhs_add);
        ReduceOp::CallArg(tx, arguoff, argeoff, val, outoff[tx], src, eid);
        tx += stride_x;
      }
      ty += stride_y;
    }
  }
};

/////////////////////////// SpMM CSR Kernel //////////////////////////////

template <
    typename Idx, typename DType, typename BinaryOp, typename ReduceOp,
    bool UseBcast, bool UseIdx>
struct SpMMCsrTag {
  void operator()(
      const DType* ufeat, const DType* efeat, DType* out, Idx* arg_u,
      Idx* arg_e, const Idx* indptr, const Idx* indices, const Idx* edge_map,
      int64_t num_rows, int64_t num_cols, const int64_t* ubcast_off,
      const int64_t* ebcast_off, int64_t ufeat_len, int64_t efeat_len,
      int64_t out_len, sycl::nd_item<2> item) const {
    int ty =
        item.get_group(0) * item.get_local_range(1) + item.get_local_id(1);
    const Idx stride_y = item.get_local_range(1) * item.get_group_range(0);
    const int stride_x = item.get_local_range(0) * item.get_group_range(1);
    while (ty < num_rows) {
      int tx =
          item.get_group(1) * item.get_local_range(0) + item.get_local_id(0);
      while (tx < out_len) {
        typename accum_dtype_sycl<DType>::type local_accum = ReduceOp::zero();
        Idx local_argu = 0, local_arge = 0;
        const int lhs_add = UseBcast ? ubcast_off[tx] : tx;
        const int rhs_add = UseBcast ? ebcast_off[tx] : tx;
        for (Idx i = indptr[ty]; i < indptr[ty + 1]; ++i) {
          const Idx eid = UseIdx ? _ldg(edge_map + i) : i;
          const Idx cid = _ldg(indices + i);
          const DType* uoff =
              BinaryOp::use_lhs ? (ufeat + cid * ufeat_len) : nullptr;
          const DType* eoff =
              BinaryOp::use_rhs ? (efeat + eid * efeat_len) : nullptr;
          DType tmp_out = BinaryOp::Call(uoff + lhs_add, eoff + rhs_add);
          ReduceOp::Call(
              &local_accum, &local_argu, &local_arge, tmp_out, cid, eid);
        }
        out[ty * out_len + tx] += static_cast<DType>(local_accum);
        if (ReduceOp::require_arg && BinaryOp::use_lhs)
          arg_u[ty * out_len + tx] = local_argu;
        if (ReduceOp::require_arg && BinaryOp::use_rhs)
          arg_e[ty * out_len + tx] = local_arge;
        tx += stride_x;
      }
      ty += stride_y;
    }
  }
};

/////////////////////////// SpMM Cmp Csr Hetero Kernel //////////////////////

template <
    typename Idx, typename DType, typename BinaryOp, typename ReduceOp,
    bool UseBcast, bool UseIdx>
struct SpMMCmpCsrHeteroTag {
  void operator()(
      const DType* ufeat, const DType* efeat, DType* out, Idx* arg_u,
      Idx* arg_e, Idx* arg_u_ntype, Idx* arg_e_etype, const Idx* indptr,
      const Idx* indices, const Idx* edge_map, int64_t num_rows,
      int64_t num_cols, const int64_t* ubcast_off,
      const int64_t* ebcast_off, int64_t ufeat_len, int64_t efeat_len,
      int64_t out_len, const int src_type, const int etype,
      sycl::nd_item<2> item) const {
    int ty =
        item.get_group(1) * item.get_local_range(1) + item.get_local_id(1);
    const Idx stride_y = item.get_local_range(1) * item.get_group_range(1);
    const int stride_x = item.get_local_range(0) * item.get_group_range(0);
    while (ty < num_rows) {
      int tx =
          item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
      while (tx < out_len) {
        using accum_type = typename accum_dtype_sycl<DType>::type;
        accum_type local_accum =
            static_cast<accum_type>(out[ty * out_len + tx]);
        Idx local_argu = 0, local_arge = 0;
        const int lhs_add = UseBcast ? ubcast_off[tx] : tx;
        const int rhs_add = UseBcast ? ebcast_off[tx] : tx;
        for (Idx i = indptr[ty]; i < indptr[ty + 1]; ++i) {
          const Idx eid = UseIdx ? _ldg(edge_map + i) : i;
          const Idx cid = _ldg(indices + i);
          const DType* uoff =
              BinaryOp::use_lhs ? (ufeat + cid * ufeat_len) : nullptr;
          const DType* eoff =
              BinaryOp::use_rhs ? (efeat + eid * efeat_len) : nullptr;
          DType tmp_out = BinaryOp::Call(uoff + lhs_add, eoff + rhs_add);
          ReduceOp::Call(
              &local_accum, &local_argu, &local_arge, tmp_out, cid, eid);
        }
        DType new_out = static_cast<DType>(local_accum);
        if (out[ty * out_len + tx] != new_out) {
          out[ty * out_len + tx] = new_out;
          if (ReduceOp::require_arg && BinaryOp::use_lhs) {
            arg_u[ty * out_len + tx] = local_argu;
            arg_u_ntype[ty * out_len + tx] = src_type;
          }
          if (ReduceOp::require_arg && BinaryOp::use_rhs) {
            arg_e[ty * out_len + tx] = local_arge;
            arg_e_etype[ty * out_len + tx] = etype;
          }
        }
        tx += stride_x;
      }
      ty += stride_y;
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

/////////////////////////// SpMMCoo host launcher //////////////////////////

template <typename Idx, typename DType, typename BinaryOp, typename ReduceOp>
void SpMMCoo(
    const BcastOff& bcast, const COOMatrix& coo, NDArray ufeat, NDArray efeat,
    NDArray out, NDArray argu, NDArray arge) {
  const Idx* row = coo.row.Ptr<Idx>();
  const Idx* col = coo.col.Ptr<Idx>();
  const Idx* edge_map = coo.data.Ptr<Idx>();
  const DType* ufeat_data = ufeat.Ptr<DType>();
  const DType* efeat_data = efeat.Ptr<DType>();
  DType* out_data = out.Ptr<DType>();
  Idx* argu_data = argu.Ptr<Idx>();
  Idx* arge_data = arge.Ptr<Idx>();
  auto& queue = runtime::getCurrentSYCLQueue();
  const int64_t N = coo.num_rows, M = coo.num_cols, E = coo.row->shape[0];

  int64_t *ubcast_off = nullptr, *ebcast_off = nullptr;
  int64_t len = bcast.out_len, lhs_len = bcast.lhs_len, rhs_len = bcast.rhs_len;

  int64_t out_size = out.NumElements();
  const int nt = dgl::sycl::FindNumThreads(out_size);
  const int nb = (out_size + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_FillKernel<DType>), nb, nt, 0, queue, out_data, out_size,
      ReduceOp::zero());

  const int ntx = dgl::sycl::FindNumThreads(len);
  const int nty = dgl::sycl::SYCL_MAX_NUM_THREADS / ntx;
  const int nbx = (len + ntx - 1) / ntx;
  const int nby = dgl::sycl::FindNumBlocks((E + nty - 1) / nty);
  const bool use_idx = !IsNullArray(coo.data);

  BCAST_IDX_CTX_SWITCH_SYCL(
      bcast, use_idx, ufeat->ctx, ubcast_off, ebcast_off, {
        using KernelTag =
            SpMMCooTag<Idx, DType, BinaryOp, ReduceOp, UseBcast_, UseIdx_>;
        SYCL_KERNEL_CALL_2D(
            KernelTag, nbx, nby, ntx, nty, queue, ufeat_data, efeat_data,
            out_data, argu_data, arge_data, row, col, edge_map, N, M, E,
            ubcast_off, ebcast_off, lhs_len, rhs_len, len);
      });

  if (ReduceOp::require_arg) {
    BCAST_IDX_CTX_SWITCH_SYCL(
        bcast, use_idx, ufeat->ctx, ubcast_off, ebcast_off, {
          using KernelTag =
              ArgSpMMCooTag<Idx, DType, BinaryOp, ReduceOp, UseBcast_,
                            UseIdx_>;
          SYCL_KERNEL_CALL_2D(
              KernelTag, nbx, nby, ntx, nty, queue, ufeat_data, efeat_data,
              out_data, argu_data, arge_data, row, col, edge_map, N, M, E,
              ubcast_off, ebcast_off, lhs_len, rhs_len, len);
        });
  }
}

/////////////////////////// SpMMCsr host launcher //////////////////////////

template <typename Idx, typename DType, typename BinaryOp, typename ReduceOp>
void SpMMCsr(
    const BcastOff& bcast, const CSRMatrix& csr, NDArray ufeat, NDArray efeat,
    NDArray out, NDArray argu, NDArray arge) {
  const Idx* indptr = csr.indptr.Ptr<Idx>();
  const Idx* indices = csr.indices.Ptr<Idx>();
  const Idx* edge_map = csr.data.Ptr<Idx>();
  const DType* ufeat_data = ufeat.Ptr<DType>();
  const DType* efeat_data = efeat.Ptr<DType>();
  DType* out_data = out.Ptr<DType>();
  Idx* argu_data = argu.Ptr<Idx>();
  Idx* arge_data = arge.Ptr<Idx>();

  auto& queue = runtime::getCurrentSYCLQueue();

  int64_t *ubcast_off = nullptr, *ebcast_off = nullptr;
  int64_t len = bcast.out_len, lhs_len = bcast.lhs_len, rhs_len = bcast.rhs_len;
  const int ntx = dgl::sycl::FindNumThreads(len);
  const int nty = dgl::sycl::SYCL_MAX_NUM_THREADS / ntx;
  const int nby = (len + ntx - 1) / ntx;
  const int nbx =
      dgl::sycl::FindNumBlocks((csr.num_rows + nty - 1) / nty);
  const bool use_idx = !IsNullArray(csr.data);

  BCAST_IDX_CTX_SWITCH_SYCL(
      bcast, use_idx, ufeat->ctx, ubcast_off, ebcast_off, {
        using KernelTag =
            SpMMCsrTag<Idx, DType, BinaryOp, ReduceOp, UseBcast_, UseIdx_>;
        SYCL_KERNEL_CALL_2D(
            KernelTag, nbx, nby, ntx, nty, queue, ufeat_data, efeat_data,
            out_data, argu_data, arge_data, indptr, indices, edge_map,
            csr.num_rows, csr.num_cols, ubcast_off, ebcast_off, lhs_len,
            rhs_len, len);
      });
}

/////////////////////////// SpMMCmpCsrHetero host launcher /////////////////

template <typename Idx, typename DType, typename BinaryOp, typename ReduceOp>
void SpMMCmpCsrHetero(
    const BcastOff& bcast, const CSRMatrix& csr, NDArray ufeat, NDArray efeat,
    NDArray out, NDArray argu, NDArray arge, NDArray argu_ntype,
    NDArray arge_etype, const int src_type, const int etype) {
  const Idx* indptr = csr.indptr.Ptr<Idx>();
  const Idx* indices = csr.indices.Ptr<Idx>();
  const Idx* edge_map = csr.data.Ptr<Idx>();
  const DType* ufeat_data = ufeat.Ptr<DType>();
  const DType* efeat_data = efeat.Ptr<DType>();
  DType* out_data = out.Ptr<DType>();
  Idx* argu_data = argu.Ptr<Idx>();
  Idx* arge_data = arge.Ptr<Idx>();

  auto& queue = runtime::getCurrentSYCLQueue();

  int64_t *ubcast_off = nullptr, *ebcast_off = nullptr;
  int64_t len = bcast.out_len, lhs_len = bcast.lhs_len, rhs_len = bcast.rhs_len;
  const int ntx = dgl::sycl::FindNumThreads(len);
  const int nty = dgl::sycl::SYCL_MAX_NUM_THREADS / ntx;
  const int nbx = (len + ntx - 1) / ntx;
  const int nby =
      dgl::sycl::FindNumBlocks((csr.num_rows + nty - 1) / nty);
  const bool use_idx = !IsNullArray(csr.data);

  BCAST_IDX_CTX_SWITCH_SYCL(
      bcast, use_idx, ufeat->ctx, ubcast_off, ebcast_off, {
        using KernelTag = SpMMCmpCsrHeteroTag<
            Idx, DType, BinaryOp, ReduceOp, UseBcast_, UseIdx_>;
        SYCL_KERNEL_CALL_2D(
            KernelTag, nbx, nby, ntx, nty, queue, ufeat_data, efeat_data,
            out_data, argu_data, arge_data,
            static_cast<Idx*>(argu_ntype->data),
            static_cast<Idx*>(arge_etype->data), indptr, indices, edge_map,
            csr.num_rows, csr.num_cols, ubcast_off, ebcast_off, lhs_len,
            rhs_len, len, src_type, etype);
      });
}

}  // namespace sycl
}  // namespace aten
}  // namespace dgl