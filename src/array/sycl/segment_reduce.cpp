/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/segment_reduce.cpp
 * @brief Segment reduce SYCL implementation
 */
#include <dgl/array.h>
#include <dgl/base_heterograph.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {
using runtime::NDArray;
using namespace dgl::sycl;
namespace aten {
namespace sycl {

template <typename DType>
struct accum_dtype {
  typedef float type;
};
template <>
struct accum_dtype<float> {
  typedef float type;
};
template <>
struct accum_dtype<double> {
  typedef double type;
};
template <>
struct accum_dtype<sycl::half> {
  typedef float type;
};

/////////////////////////// Reduce functors /////////////////////////////

template <typename IdType, typename DType>
struct ReduceSum {
  static constexpr bool require_arg = false;
  static inline DType zero() { return static_cast<DType>(0); }
  static inline void Call(
      typename accum_dtype<DType>::type* accum, IdType* arg, DType val,
      IdType id) {
    *accum += static_cast<typename accum_dtype<DType>::type>(val);
  }
};

template <typename IdType, typename DType>
struct ReduceMax {
  static constexpr bool require_arg = true;
  static inline DType zero() {
    return -std::numeric_limits<float>::infinity();
  }
  static inline void Call(
      typename accum_dtype<DType>::type* accum, IdType* arg, DType val,
      IdType id) {
    auto val_f = static_cast<decltype(*accum)>(val);
    if (*accum < val_f) {
      *accum = val_f;
      *arg = id;
    }
  }
};

template <typename IdType, typename DType>
struct ReduceMin {
  static constexpr bool require_arg = true;
  static inline DType zero() {
    return std::numeric_limits<float>::infinity();
  }
  static inline void Call(
      typename accum_dtype<DType>::type* accum, IdType* arg, DType val,
      IdType id) {
    auto val_f = static_cast<decltype(*accum)>(val);
    if (*accum > val_f) {
      *accum = val_f;
      *arg = id;
    }
  }
};

/////////////////////////// Kernel: SegmentReduce /////////////////////////////

template <typename IdType, typename DType, typename ReduceOp>
void SegmentReduceKernel(
    const DType* feat, const IdType* offsets, DType* out, IdType* arg,
    int64_t n, int64_t dim, int nbx, int nby, int ntx,
    sycl::nd_item<1> item) {
  int gidx = item.get_global_id(0);
  int block_x = gidx / ntx;
  int thread_x = gidx % ntx;
  int row = block_x / nby;
  int col = (block_x % nby) * ntx + thread_x;

  while (row < n) {
    int c = col;
    while (c < dim) {
      typename accum_dtype<DType>::type local_accum =
          static_cast<typename accum_dtype<DType>::type>(ReduceOp::zero());
      IdType local_arg = -1;
      for (IdType i = offsets[row]; i < offsets[row + 1]; ++i) {
        ReduceOp::Call(&local_accum, &local_arg, feat[i * dim + c], i);
      }
      out[row * dim + c] = static_cast<DType>(local_accum);
      if (ReduceOp::require_arg) arg[row * dim + c] = local_arg;
      c += nby * ntx;
    }
    row += nbx;
  }
}

/////////////////////////// Kernel: ScatterAdd /////////////////////////////

template <typename IdType, typename DType>
void ScatterAddKernel(
    const DType* feat, const IdType* idx, DType* out, int64_t n, int64_t dim,
    int nbx, int nby, int ntx, sycl::nd_item<1> item) {
  int gidx = item.get_global_id(0);
  int block_x = gidx / ntx;
  int thread_x = gidx % ntx;
  int row = block_x / nby;
  int col = (block_x % nby) * ntx + thread_x;

  while (row < n) {
    const int write_row = idx[row];
    int c = col;
    while (c < dim) {
      auto ref = sycl::atomic_ref<
          DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
          sycl::access::address_space::global_space>(
          out[write_row * dim + c]);
      ref += feat[row * dim + c];
      c += nby * ntx;
    }
    row += nbx;
  }
}

/////////////////////////// Kernel: UpdateGradMinMaxHetero /////////////////////////////

template <typename IdType, typename DType>
void UpdateGradMinMaxHeteroKernel(
    const DType* feat, const IdType* idx, const IdType* idx_type, DType* out,
    int64_t n, int64_t dim, int type, sycl::nd_item<1> item) {
  unsigned int tId = item.get_local_id(0);
  unsigned int laneId = tId & 31;
  unsigned int gId = item.get_global_id(0);
  unsigned int warpId = gId >> 5;
  unsigned int warp_size = 32;
  unsigned int row = warpId;

  while (row < n) {
    for (unsigned int c = laneId; c < dim; c += warp_size) {
      const unsigned int idx_pos = row * dim + c;
      if (type == idx_type[idx_pos]) {
        const int write_row = idx[idx_pos];
        auto ref = sycl::atomic_ref<
            DType, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space>(
            out[write_row * dim + c]);
        ref += feat[idx_pos];
      }
    }
    row += item.get_global_range(0) >> 5;
  }
}

/////////////////////////// Kernel: BackwardSegmentCmp /////////////////////////////

template <typename IdType, typename DType>
void BackwardSegmentCmpKernel(
    const DType* feat, const IdType* arg, DType* out, int64_t n, int64_t dim,
    int nbx, int nby, int ntx, sycl::nd_item<1> item) {
  int gidx = item.get_global_id(0);
  int block_x = gidx / ntx;
  int thread_x = gidx % ntx;
  int row = block_x / nby;
  int col = (block_x % nby) * ntx + thread_x;

  while (row < n) {
    int c = col;
    while (c < dim) {
      int write_row = arg[row * dim + c];
      if (write_row >= 0) {
        out[write_row * dim + c] = feat[row * dim + c];
      }
      c += nby * ntx;
    }
    row += nbx;
  }
}

/////////////////////////// Host launcher: SegmentReduce /////////////////////////////

template <typename IdType, typename DType, typename ReduceOp>
void SegmentReduceImpl(
    NDArray feat, NDArray offsets, NDArray out, NDArray arg) {
  const DType* feat_data = feat.Ptr<DType>();
  const IdType* offsets_data = offsets.Ptr<IdType>();
  DType* out_data = out.Ptr<DType>();
  IdType* arg_data = arg.Ptr<IdType>();

  auto& queue = runtime::getCurrentSYCLQueue();
  int64_t n = out->shape[0];
  int64_t dim = 1;
  for (int i = 1; i < out->ndim; ++i) dim *= out->shape[i];

  const int ntx = FindNumThreads(dim);
  const int nbx = FindNumBlocks(n);
  const int nby = FindNumBlocks((dim + ntx - 1) / ntx);
  const int nblks = nbx * nby;
  const int nthrs = ntx;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<SegmentReduceKernel<IdType, DType, ReduceOp>>(
        sycl::nd_range<1>(sycl::range<1>(nblks * nthrs),
                          sycl::range<1>(nthrs)),
        [=](sycl::nd_item<1> item) {
          SegmentReduceKernel<IdType, DType, ReduceOp>(
              feat_data, offsets_data, out_data, arg_data,
              n, dim, nbx, nby, ntx, item);
        });
  });
}

/////////////////////////// Host launcher: ScatterAdd /////////////////////////////

template <typename IdType, typename DType>
void ScatterAddImpl(NDArray feat, NDArray idx, NDArray out) {
  const DType* feat_data = feat.Ptr<DType>();
  const IdType* idx_data = idx.Ptr<IdType>();
  DType* out_data = out.Ptr<DType>();

  auto& queue = runtime::getCurrentSYCLQueue();
  int64_t n = feat->shape[0];
  int64_t dim = 1;
  for (int i = 1; i < out->ndim; ++i) dim *= out->shape[i];

  const int ntx = FindNumThreads(dim);
  const int nbx = FindNumBlocks(n);
  const int nby = FindNumBlocks((dim + ntx - 1) / ntx);
  const int nblks = nbx * nby;
  const int nthrs = ntx;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<ScatterAddKernel<IdType, DType>>(
        sycl::nd_range<1>(sycl::range<1>(nblks * nthrs),
                          sycl::range<1>(nthrs)),
        [=](sycl::nd_item<1> item) {
          ScatterAddKernel<IdType, DType>(
              feat_data, idx_data, out_data, n, dim, nbx, nby, ntx, item);
        });
  });
}

/////////////////////////// Host launcher: UpdateGradMinMax_hetero /////////////////////////////

template <typename IdType, typename DType>
void UpdateGradMinMax_heteroImpl(
    const HeteroGraphPtr& graph, const std::string& op,
    const std::vector<NDArray>& list_feat, const std::vector<NDArray>& list_idx,
    const std::vector<NDArray>& list_idx_types,
    std::vector<NDArray>* list_out) {
  auto& queue = runtime::getCurrentSYCLQueue();
  if (op == "copy_lhs" || op == "copy_rhs") {
    std::vector<std::vector<dgl_id_t>> src_dst_ntypes(
        graph->NumVertexTypes(), std::vector<dgl_id_t>());
    for (dgl_type_t etype = 0; etype < graph->NumEdgeTypes(); ++etype) {
      auto pair = graph->meta_graph()->FindEdge(etype);
      const dgl_id_t dst_ntype = pair.first;
      const dgl_id_t src_ntype = pair.second;
      auto same_src_dst_ntype = std::find(
          std::begin(src_dst_ntypes[dst_ntype]),
          std::end(src_dst_ntypes[dst_ntype]), src_ntype);
      if (op == "copy_lhs" &&
          same_src_dst_ntype != std::end(src_dst_ntypes[dst_ntype]))
        continue;
      src_dst_ntypes[dst_ntype].push_back(src_ntype);
      const DType* feat_data = list_feat[dst_ntype].Ptr<DType>();
      const IdType* idx_data = list_idx[dst_ntype].Ptr<IdType>();
      const IdType* idx_type_data = list_idx_types[dst_ntype].Ptr<IdType>();
      int t = (op == "copy_lhs") ? static_cast<int>(src_ntype) : static_cast<int>(etype);
      DType* out_data = (*list_out)[t].Ptr<DType>();
      int dim = 1;
      for (int i = 1; i < (*list_out)[t]->ndim; ++i)
        dim *= (*list_out)[t]->shape[i];
      int n = list_feat[dst_ntype]->shape[0];
      const int th_per_row = 32;
      const int ntx = 128;
      const int nbx = FindNumBlocks((n * th_per_row + ntx - 1) / ntx);
      const int nblks = nbx;
      const int nthrs = ntx;

      queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for<UpdateGradMinMaxHeteroKernel<IdType, DType>>(
            sycl::nd_range<1>(sycl::range<1>(nblks * nthrs),
                              sycl::range<1>(nthrs)),
            [=](sycl::nd_item<1> item) {
              UpdateGradMinMaxHeteroKernel<IdType, DType>(
                  feat_data, idx_data, idx_type_data, out_data, n, dim, t, item);
            });
      });
    }
  }
}

/////////////////////////// Host launcher: BackwardSegmentCmp /////////////////////////////

template <typename IdType, typename DType>
void BackwardSegmentCmpImpl(NDArray feat, NDArray arg, NDArray out) {
  const DType* feat_data = feat.Ptr<DType>();
  const IdType* arg_data = arg.Ptr<IdType>();
  DType* out_data = out.Ptr<DType>();

  auto& queue = runtime::getCurrentSYCLQueue();
  int64_t n = feat->shape[0];
  int64_t dim = 1;
  for (int i = 1; i < out->ndim; ++i) dim *= out->shape[i];

  const int ntx = FindNumThreads(dim);
  const int nbx = FindNumBlocks(n);
  const int nby = FindNumBlocks((dim + ntx - 1) / ntx);
  const int nblks = nbx * nby;
  const int nthrs = ntx;

  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for<BackwardSegmentCmpKernel<IdType, DType>>(
        sycl::nd_range<1>(sycl::range<1>(nblks * nthrs),
                          sycl::range<1>(nthrs)),
        [=](sycl::nd_item<1> item) {
          BackwardSegmentCmpKernel<IdType, DType>(
              feat_data, arg_data, out_data, n, dim, nbx, nby, ntx, item);
        });
  });
}

}  // namespace sycl
}  // namespace aten
}  // namespace dgl

/////////////////////////// Impl dispatch layer /////////////////////////////

namespace dgl {
namespace aten {

template <int XPU, typename IdType, typename DType>
void SegmentReduce(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg) {
  if (op == "sum") {
    sycl::SegmentReduceImpl<IdType, DType, sycl::ReduceSum<IdType, DType>>(
        feat, offsets, out, arg);
  } else if (op == "max") {
    sycl::SegmentReduceImpl<IdType, DType, sycl::ReduceMax<IdType, DType>>(
        feat, offsets, out, arg);
  } else if (op == "min") {
    sycl::SegmentReduceImpl<IdType, DType, sycl::ReduceMin<IdType, DType>>(
        feat, offsets, out, arg);
  } else {
    LOG(FATAL) << "Not implemented";
  }
}

template <int XPU, typename IdType, typename DType>
void ScatterAdd(NDArray feat, NDArray idx, NDArray out) {
  sycl::ScatterAddImpl<IdType, DType>(feat, idx, out);
}

template <int XPU, typename IdType, typename DType>
void UpdateGradMinMax_hetero(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out) {
  sycl::UpdateGradMinMax_heteroImpl<IdType, DType>(
      g, op, feat, idx, idx_etype, out);
}

template <int XPU, typename IdType, typename DType>
void BackwardSegmentCmp(NDArray feat, NDArray arg, NDArray out) {
  sycl::BackwardSegmentCmpImpl<IdType, DType>(feat, arg, out);
}

template void SegmentReduce<kDGLSYCL, int32_t, sycl::half>(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg);
template void SegmentReduce<kDGLSYCL, int64_t, sycl::half>(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg);
template void SegmentReduce<kDGLSYCL, int32_t, float>(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg);
template void SegmentReduce<kDGLSYCL, int64_t, float>(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg);
template void SegmentReduce<kDGLSYCL, int32_t, double>(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg);
template void SegmentReduce<kDGLSYCL, int64_t, double>(
    const std::string& op, NDArray feat, NDArray offsets, NDArray out,
    NDArray arg);

template void ScatterAdd<kDGLSYCL, int32_t, sycl::half>(
    NDArray feat, NDArray idx, NDArray out);
template void ScatterAdd<kDGLSYCL, int64_t, sycl::half>(
    NDArray feat, NDArray idx, NDArray out);
template void ScatterAdd<kDGLSYCL, int32_t, float>(
    NDArray feat, NDArray idx, NDArray out);
template void ScatterAdd<kDGLSYCL, int64_t, float>(
    NDArray feat, NDArray idx, NDArray out);
template void ScatterAdd<kDGLSYCL, int32_t, double>(
    NDArray feat, NDArray idx, NDArray out);
template void ScatterAdd<kDGLSYCL, int64_t, double>(
    NDArray feat, NDArray idx, NDArray out);

template void UpdateGradMinMax_hetero<kDGLSYCL, int32_t, sycl::half>(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out);
template void UpdateGradMinMax_hetero<kDGLSYCL, int64_t, sycl::half>(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out);
template void UpdateGradMinMax_hetero<kDGLSYCL, int32_t, float>(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out);
template void UpdateGradMinMax_hetero<kDGLSYCL, int64_t, float>(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out);
template void UpdateGradMinMax_hetero<kDGLSYCL, int32_t, double>(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out);
template void UpdateGradMinMax_hetero<kDGLSYCL, int64_t, double>(
    const HeteroGraphPtr& g, const std::string& op,
    const std::vector<NDArray>& feat, const std::vector<NDArray>& idx,
    const std::vector<NDArray>& idx_etype, std::vector<NDArray>* out);

template void BackwardSegmentCmp<kDGLSYCL, int32_t, sycl::half>(
    NDArray feat, NDArray arg, NDArray out);
template void BackwardSegmentCmp<kDGLSYCL, int64_t, sycl::half>(
    NDArray feat, NDArray arg, NDArray out);
template void BackwardSegmentCmp<kDGLSYCL, int32_t, float>(
    NDArray feat, NDArray arg, NDArray out);
template void BackwardSegmentCmp<kDGLSYCL, int64_t, float>(
    NDArray feat, NDArray arg, NDArray out);
template void BackwardSegmentCmp<kDGLSYCL, int32_t, double>(
    NDArray feat, NDArray arg, NDArray out);
template void BackwardSegmentCmp<kDGLSYCL, int64_t, double>(
    NDArray feat, NDArray arg, NDArray out);

}  // namespace aten
}  // namespace dgl