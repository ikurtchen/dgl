/**
 *  Copyright (c) 2024 by Contributors
 * @file graph/sampling/randomwalks/sycl/randomwalk_gpu.cpp
 * @brief SYCL random walk sampling
 */

#include <dgl/array.h>
#include <dgl/base_heterograph.h>
#include <dgl/random.h>
#include <dgl/runtime/device_api.h>

#include <sycl/sycl.hpp>
#include <tuple>
#include <utility>
#include <vector>

#include "../../../../runtime/sycl/sycl_common.h"
#include "../../../../array/sycl/sycl_utils.h"

namespace dgl {
namespace sampling {
namespace impl {
template <typename IdxType>
class FrequencyHashmap {
 public:
  FrequencyHashmap(
      int64_t num_dst, int64_t num_items_each_dst, DGLContext ctx,
      sycl::queue& queue, int64_t edge_table_scale = 3);
  ~FrequencyHashmap();
  std::tuple<IdArray, IdArray, IdArray> Topk(
      const IdxType* src_data, const IdxType* dst_data, DGLDataType dtype,
      const int64_t num_edges, const int64_t num_edges_per_node,
      const int64_t num_pick);
};
};  // namespace impl
};  // namespace sampling
};  // namespace dgl

namespace dgl {

using namespace dgl::runtime;
using namespace dgl::aten;
using namespace dgl::sycl;

namespace sampling {

namespace impl {

namespace {

template <typename IdType>
struct GraphKernelData {
  const IdType* in_ptr;
  const IdType* in_cols;
  const IdType* data;
};

template <typename IdType, typename FloatType, int BLOCK_SIZE, int TILE_SIZE>
void _RandomWalkKernel(
    const uint64_t rand_seed, const IdType* seed_data, const int64_t num_seeds,
    const IdType* metapath_data, const uint64_t max_num_steps,
    const GraphKernelData<IdType>* graphs, const FloatType* restart_prob_data,
    const int64_t restart_prob_size, const int64_t max_nodes,
    IdType* out_traces_data, IdType* out_eids_data, sycl::nd_item<1> item) {
  int64_t idx = item.get_group(0) * TILE_SIZE + item.get_local_id(0);
  int64_t last_idx =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE, num_seeds);
  int64_t trace_length = (max_num_steps + 1);
  uint64_t pcg_state = rand_seed + idx;

  while (idx < last_idx) {
    IdType curr = seed_data[idx];
    IdType* traces_data_ptr = &out_traces_data[idx * trace_length];
    IdType* eids_data_ptr = &out_eids_data[idx * max_num_steps];
    *(traces_data_ptr++) = curr;
    int64_t step_idx;
    for (step_idx = 0; step_idx < max_num_steps; ++step_idx) {
      IdType metapath_id = metapath_data[step_idx];
      const GraphKernelData<IdType>& graph = graphs[metapath_id];
      const int64_t in_row_start = graph.in_ptr[curr];
      const int64_t deg = graph.in_ptr[curr + 1] - graph.in_ptr[curr];
      if (deg == 0) {
        break;
      }
      pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      uint32_t rot = pcg_state >> 59u;
      uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
      const int64_t num = rnd % deg;
      IdType pick = graph.in_cols[in_row_start + num];
      IdType eid =
          (graph.data ? graph.data[in_row_start + num] : in_row_start + num);
      *traces_data_ptr = pick;
      *eids_data_ptr = eid;

      pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      rot = pcg_state >> 59u;
      rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
      float uniform = (rnd >> 8) * 0x1.0p-24f;

      if ((restart_prob_size > 1) &&
          (uniform < restart_prob_data[step_idx])) {
        break;
      } else if (
          (restart_prob_size == 1) &&
          (uniform < restart_prob_data[0])) {
        break;
      }
      ++traces_data_ptr;
      ++eids_data_ptr;
      curr = pick;
    }
    for (; step_idx < max_num_steps; ++step_idx) {
      *(traces_data_ptr++) = -1;
      *(eids_data_ptr++) = -1;
    }
    idx += BLOCK_SIZE;
  }
}

template <typename IdType, typename FloatType, int BLOCK_SIZE, int TILE_SIZE>
void _RandomWalkBiasedKernel(
    const uint64_t rand_seed, const IdType* seed_data, const int64_t num_seeds,
    const IdType* metapath_data, const uint64_t max_num_steps,
    const GraphKernelData<IdType>* graphs, const FloatType** probs,
    const FloatType** prob_sums, const FloatType* restart_prob_data,
    const int64_t restart_prob_size, const int64_t max_nodes,
    IdType* out_traces_data, IdType* out_eids_data, sycl::nd_item<1> item) {
  int64_t idx = item.get_group(0) * TILE_SIZE + item.get_local_id(0);
  int64_t last_idx =
      sycl::min(static_cast<int64_t>(item.get_group(0) + 1) * TILE_SIZE, num_seeds);
  int64_t trace_length = (max_num_steps + 1);
  uint64_t pcg_state = rand_seed + idx;

  while (idx < last_idx) {
    IdType curr = seed_data[idx];
    IdType* traces_data_ptr = &out_traces_data[idx * trace_length];
    IdType* eids_data_ptr = &out_eids_data[idx * max_num_steps];
    *(traces_data_ptr++) = curr;
    int64_t step_idx;
    for (step_idx = 0; step_idx < max_num_steps; ++step_idx) {
      IdType metapath_id = metapath_data[step_idx];
      const GraphKernelData<IdType>& graph = graphs[metapath_id];
      const int64_t in_row_start = graph.in_ptr[curr];
      const int64_t deg = graph.in_ptr[curr + 1] - graph.in_ptr[curr];
      if (deg == 0) {
        break;
      }

      const FloatType* prob_sum = prob_sums[metapath_id];
      const FloatType* prob = probs[metapath_id];
      int64_t num;
      if (prob == nullptr) {
        pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        num = rnd % deg;
      } else {
        pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
        uint32_t rot = pcg_state >> 59u;
        uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
        float uniform = (rnd >> 8) * 0x1.0p-24f;
        auto rnd_sum_w = prob_sum[curr] * uniform;
        FloatType sum_w{0.};
        for (num = 0; num < deg; ++num) {
          sum_w += prob[in_row_start + num];
          if (sum_w >= rnd_sum_w) break;
        }
      }

      IdType pick = graph.in_cols[in_row_start + num];
      IdType eid =
          (graph.data ? graph.data[in_row_start + num] : in_row_start + num);
      *traces_data_ptr = pick;
      *eids_data_ptr = eid;

      pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
      uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
      uint32_t rot = pcg_state >> 59u;
      uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
      float uniform_restart = (rnd >> 8) * 0x1.0p-24f;

      if ((restart_prob_size > 1) &&
          (uniform_restart < restart_prob_data[step_idx])) {
        break;
      } else if (
          (restart_prob_size == 1) &&
          (uniform_restart < restart_prob_data[0])) {
        break;
      }
      ++traces_data_ptr;
      ++eids_data_ptr;
      curr = pick;
    }
    for (; step_idx < max_num_steps; ++step_idx) {
      *(traces_data_ptr++) = -1;
      *(eids_data_ptr++) = -1;
    }
    idx += BLOCK_SIZE;
  }
}

}  // namespace

template <DGLDeviceType XPU, typename IdType>
std::pair<IdArray, IdArray> RandomWalkUniform(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    FloatArray restart_prob) {
  const int64_t max_num_steps = metapath->shape[0];
  const IdType* metapath_data = static_cast<IdType*>(metapath->data);
  const int64_t begin_ntype =
      hg->meta_graph()->FindEdge(metapath_data[0]).first;
  const int64_t max_nodes = hg->NumVertices(begin_ntype);
  int64_t num_etypes = hg->NumEdgeTypes();
  auto ctx = seeds->ctx;

  const IdType* seed_data = static_cast<const IdType*>(seeds->data);
  CHECK(seeds->ndim == 1) << "seeds shape is not one dimension.";
  const int64_t num_seeds = seeds->shape[0];
  int64_t trace_length = max_num_steps + 1;
  IdArray traces = IdArray::Empty({num_seeds, trace_length}, seeds->dtype, ctx);
  IdArray eids = IdArray::Empty({num_seeds, max_num_steps}, seeds->dtype, ctx);
  IdType* traces_data = traces.Ptr<IdType>();
  IdType* eids_data = eids.Ptr<IdType>();

  std::vector<GraphKernelData<IdType>> h_graphs(num_etypes);
  for (int64_t etype = 0; etype < num_etypes; ++etype) {
    const CSRMatrix& csr = hg->GetCSRMatrix(etype);
    h_graphs[etype].in_ptr = static_cast<const IdType*>(csr.indptr->data);
    h_graphs[etype].in_cols = static_cast<const IdType*>(csr.indices->data);
    h_graphs[etype].data =
        (CSRHasData(csr) ? static_cast<const IdType*>(csr.data->data)
                         : nullptr);
  }
  auto& queue = runtime::getCurrentSYCLQueue();
  auto device = DeviceAPI::Get(ctx);
  auto d_graphs = static_cast<GraphKernelData<IdType>*>(device->AllocWorkspace(
      ctx, (num_etypes) * sizeof(GraphKernelData<IdType>)));
  device->CopyDataFromTo(
      h_graphs.data(), 0, d_graphs, 0,
      (num_etypes) * sizeof(GraphKernelData<IdType>), DGLContext{kDGLCPU, 0},
      ctx, hg->GetCSRMatrix(0).indptr->dtype);
  auto d_metapath = metapath.CopyTo(ctx);
  const IdType* d_metapath_data = static_cast<IdType*>(d_metapath->data);

  constexpr int BLOCK_SIZE = 256;
  constexpr int TILE_SIZE = BLOCK_SIZE * 4;
  const uint64_t random_seed = RandomEngine::ThreadLocal()->RandInt(1000000000);
  ATEN_FLOAT_TYPE_SWITCH(
      restart_prob->dtype, FloatType, "random walk GPU kernel", {
        CHECK(restart_prob->ctx.device_type == kDGLSYCL)
            << "restart prob should be on SYCL device.";
        CHECK(restart_prob->ndim == 1) << "restart prob dimension should be 1.";
        const FloatType* restart_prob_data = restart_prob.Ptr<FloatType>();
        const int64_t restart_prob_size = restart_prob->shape[0];
        int nb = (num_seeds + TILE_SIZE - 1) / TILE_SIZE;
        SYCL_KERNEL_CALL(
            (_RandomWalkKernel<IdType, FloatType, BLOCK_SIZE, TILE_SIZE>), nb,
            BLOCK_SIZE, 0, queue, random_seed, seed_data, num_seeds,
            d_metapath_data, max_num_steps, d_graphs, restart_prob_data,
            restart_prob_size, max_nodes, traces_data, eids_data, item);
      });

  device->FreeWorkspace(ctx, d_graphs);
  return std::make_pair(traces, eids);
}

template <DGLDeviceType XPU, typename FloatType, typename IdType>
std::pair<IdArray, IdArray> RandomWalkBiased(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, FloatArray restart_prob) {
  const int64_t max_num_steps = metapath->shape[0];
  const IdType* metapath_data = static_cast<IdType*>(metapath->data);
  const int64_t begin_ntype =
      hg->meta_graph()->FindEdge(metapath_data[0]).first;
  const int64_t max_nodes = hg->NumVertices(begin_ntype);
  int64_t num_etypes = hg->NumEdgeTypes();
  auto ctx = seeds->ctx;

  const IdType* seed_data = static_cast<const IdType*>(seeds->data);
  CHECK(seeds->ndim == 1) << "seeds shape is not one dimension.";
  const int64_t num_seeds = seeds->shape[0];
  int64_t trace_length = max_num_steps + 1;
  IdArray traces = IdArray::Empty({num_seeds, trace_length}, seeds->dtype, ctx);
  IdArray eids = IdArray::Empty({num_seeds, max_num_steps}, seeds->dtype, ctx);
  IdType* traces_data = traces.Ptr<IdType>();
  IdType* eids_data = eids.Ptr<IdType>();

  auto& queue = runtime::getCurrentSYCLQueue();
  auto device = DeviceAPI::Get(ctx);
  assert(num_etypes == static_cast<int64_t>(prob.size()));
  std::unique_ptr<FloatType*[]> probs(new FloatType*[prob.size()]);
  std::unique_ptr<FloatType*[]> prob_sums(new FloatType*[prob.size()]);
  std::vector<FloatArray> prob_sums_arr;
  prob_sums_arr.reserve(prob.size());

  std::vector<GraphKernelData<IdType>> h_graphs(num_etypes);
  for (int64_t etype = 0; etype < num_etypes; ++etype) {
    const CSRMatrix& csr = hg->GetCSRMatrix(etype);
    h_graphs[etype].in_ptr = static_cast<const IdType*>(csr.indptr->data);
    h_graphs[etype].in_cols = static_cast<const IdType*>(csr.indices->data);
    h_graphs[etype].data =
        (CSRHasData(csr) ? static_cast<const IdType*>(csr.data->data)
                         : nullptr);

    int64_t num_segments = csr.indptr->shape[0] - 1;
    if (IsNullArray(prob[etype])) {
      probs[etype] = nullptr;
      prob_sums[etype] = nullptr;
      continue;
    }
    probs[etype] = prob[etype].Ptr<FloatType>();
    prob_sums_arr.push_back(
        FloatArray::Empty({num_segments}, prob[etype]->dtype, ctx));
    prob_sums[etype] = prob_sums_arr[etype].Ptr<FloatType>();

    std::vector<FloatType> host_probs(csr.indices->shape[0]);
    std::vector<IdType> host_offsets(num_segments + 1);
    device->CopyDataFromTo(
        probs[etype], 0, host_probs.data(), 0,
        csr.indices->shape[0] * sizeof(FloatType), ctx,
        DGLContext{kDGLCPU, 0}, prob[etype]->dtype);
    device->CopyDataFromTo(
        static_cast<const IdType*>(csr.indptr->data), 0, host_offsets.data(), 0,
        (num_segments + 1) * sizeof(IdType), ctx,
        DGLContext{kDGLCPU, 0}, csr.indptr->dtype);
    device->StreamSync(ctx, queue);

    std::vector<FloatType> host_sums(num_segments, FloatType{0.});
    for (int64_t seg = 0; seg < num_segments; ++seg) {
      for (IdType j = host_offsets[seg]; j < host_offsets[seg + 1]; ++j) {
        host_sums[seg] += host_probs[j];
      }
    }
    device->CopyDataFromTo(
        host_sums.data(), 0, prob_sums[etype], 0,
        num_segments * sizeof(FloatType), DGLContext{kDGLCPU, 0}, ctx,
        prob[etype]->dtype);
    device->StreamSync(ctx, queue);
  }

  auto d_graphs = static_cast<GraphKernelData<IdType>*>(device->AllocWorkspace(
      ctx, (num_etypes) * sizeof(GraphKernelData<IdType>)));
  device->CopyDataFromTo(
      h_graphs.data(), 0, d_graphs, 0,
      (num_etypes) * sizeof(GraphKernelData<IdType>), DGLContext{kDGLCPU, 0},
      ctx, hg->GetCSRMatrix(0).indptr->dtype);
  const FloatType** probs_dev = static_cast<const FloatType**>(
      device->AllocWorkspace(ctx, num_etypes * sizeof(FloatType*)));
  device->CopyDataFromTo(
      probs.get(), 0, probs_dev, 0, (num_etypes) * sizeof(FloatType*),
      DGLContext{kDGLCPU, 0}, ctx, prob[0]->dtype);
  const FloatType** prob_sums_dev = static_cast<const FloatType**>(
      device->AllocWorkspace(ctx, num_etypes * sizeof(FloatType*)));
  device->CopyDataFromTo(
      prob_sums.get(), 0, prob_sums_dev, 0, (num_etypes) * sizeof(FloatType*),
      DGLContext{kDGLCPU, 0}, ctx, prob[0]->dtype);
  auto d_metapath = metapath.CopyTo(ctx);
  const IdType* d_metapath_data = static_cast<IdType*>(d_metapath->data);

  constexpr int BLOCK_SIZE = 256;
  constexpr int TILE_SIZE = BLOCK_SIZE * 4;
  const uint64_t random_seed = RandomEngine::ThreadLocal()->RandInt(1000000000);
  CHECK(restart_prob->ctx.device_type == kDGLSYCL)
      << "restart prob should be on SYCL device.";
  CHECK(restart_prob->ndim == 1) << "restart prob dimension should be 1.";
  const FloatType* restart_prob_data = restart_prob.Ptr<FloatType>();
  const int64_t restart_prob_size = restart_prob->shape[0];
  int nb = (num_seeds + TILE_SIZE - 1) / TILE_SIZE;
  SYCL_KERNEL_CALL(
      (_RandomWalkBiasedKernel<IdType, FloatType, BLOCK_SIZE, TILE_SIZE>), nb,
      BLOCK_SIZE, 0, queue, random_seed, seed_data, num_seeds,
      d_metapath_data, max_num_steps, d_graphs, probs_dev, prob_sums_dev,
      restart_prob_data, restart_prob_size, max_nodes, traces_data, eids_data,
      item);

  device->FreeWorkspace(ctx, d_graphs);
  device->FreeWorkspace(ctx, probs_dev);
  device->FreeWorkspace(ctx, prob_sums_dev);
  return std::make_pair(traces, eids);
}

template <DGLDeviceType XPU, typename IdType>
std::pair<IdArray, IdArray> RandomWalk(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob) {
  bool isUniform = true;
  for (const auto& etype_prob : prob) {
    if (!IsNullArray(etype_prob)) {
      isUniform = false;
      break;
    }
  }

  auto restart_prob =
      NDArray::Empty({0}, DGLDataType{kDGLFloat, 32, 1}, DGLContext{XPU, 0});
  if (!isUniform) {
    std::pair<IdArray, IdArray> ret;
    ATEN_FLOAT_TYPE_SWITCH(prob[0]->dtype, FloatType, "probability", {
      ret = RandomWalkBiased<XPU, FloatType, IdType>(
          hg, seeds, metapath, prob, restart_prob);
    });
    return ret;
  } else {
    return RandomWalkUniform<XPU, IdType>(hg, seeds, metapath, restart_prob);
  }
}

template <DGLDeviceType XPU, typename IdType>
std::pair<IdArray, IdArray> RandomWalkWithRestart(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, double restart_prob) {
  bool isUniform = true;
  for (const auto& etype_prob : prob) {
    if (!IsNullArray(etype_prob)) {
      isUniform = false;
      break;
    }
  }

  auto device_ctx = seeds->ctx;
  auto restart_prob_array =
      NDArray::Empty({1}, DGLDataType{kDGLFloat, 64, 1}, device_ctx);
  auto device = dgl::runtime::DeviceAPI::Get(device_ctx);

  auto& queue = runtime::getCurrentSYCLQueue();
  device->CopyDataFromTo(
      &restart_prob, 0, restart_prob_array.Ptr<double>(), 0, sizeof(double),
      DGLContext{kDGLCPU, 0}, device_ctx, restart_prob_array->dtype);
  device->StreamSync(device_ctx, queue);

  if (!isUniform) {
    std::pair<IdArray, IdArray> ret;
    ATEN_FLOAT_TYPE_SWITCH(prob[0]->dtype, FloatType, "probability", {
      ret = RandomWalkBiased<XPU, FloatType, IdType>(
          hg, seeds, metapath, prob, restart_prob_array);
    });
    return ret;
  } else {
    return RandomWalkUniform<XPU, IdType>(
        hg, seeds, metapath, restart_prob_array);
  }
}

template <DGLDeviceType XPU, typename IdType>
std::pair<IdArray, IdArray> RandomWalkWithStepwiseRestart(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, FloatArray restart_prob) {
  bool isUniform = true;
  for (const auto& etype_prob : prob) {
    if (!IsNullArray(etype_prob)) {
      isUniform = false;
      break;
    }
  }

  if (!isUniform) {
    std::pair<IdArray, IdArray> ret;
    ATEN_FLOAT_TYPE_SWITCH(prob[0]->dtype, FloatType, "probability", {
      ret = RandomWalkBiased<XPU, FloatType, IdType>(
          hg, seeds, metapath, prob, restart_prob);
    });
    return ret;
  } else {
    return RandomWalkUniform<XPU, IdType>(hg, seeds, metapath, restart_prob);
  }
}

template <DGLDeviceType XPU, typename IdxType>
std::tuple<IdArray, IdArray, IdArray> SelectPinSageNeighbors(
    const IdArray src, const IdArray dst, const int64_t num_samples_per_node,
    const int64_t k) {
  CHECK(src->ctx.device_type == kDGLSYCL) << "IdArray needs be on SYCL device.";
  const IdxType* src_data = src.Ptr<IdxType>();
  const IdxType* dst_data = dst.Ptr<IdxType>();
  const int64_t num_dst_nodes = (dst->shape[0] / num_samples_per_node);
  auto ctx = src->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();
  auto frequency_hashmap = FrequencyHashmap<IdxType>(
      num_dst_nodes, num_samples_per_node, ctx, queue);
  auto ret = frequency_hashmap.Topk(
      src_data, dst_data, src->dtype, src->shape[0], num_samples_per_node, k);
  return ret;
}

template std::pair<IdArray, IdArray> RandomWalk<kDGLSYCL, int32_t>(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob);
template std::pair<IdArray, IdArray> RandomWalk<kDGLSYCL, int64_t>(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob);

template std::pair<IdArray, IdArray> RandomWalkWithRestart<kDGLSYCL, int32_t>(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, double restart_prob);
template std::pair<IdArray, IdArray> RandomWalkWithRestart<kDGLSYCL, int64_t>(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, double restart_prob);

template std::pair<IdArray, IdArray>
RandomWalkWithStepwiseRestart<kDGLSYCL, int32_t>(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, FloatArray restart_prob);
template std::pair<IdArray, IdArray>
RandomWalkWithStepwiseRestart<kDGLSYCL, int64_t>(
    const HeteroGraphPtr hg, const IdArray seeds, const TypeArray metapath,
    const std::vector<FloatArray>& prob, FloatArray restart_prob);

template std::tuple<IdArray, IdArray, IdArray>
SelectPinSageNeighbors<kDGLSYCL, int32_t>(
    const IdArray src, const IdArray dst, const int64_t num_samples_per_node,
    const int64_t k);
template std::tuple<IdArray, IdArray, IdArray>
SelectPinSageNeighbors<kDGLSYCL, int64_t>(
    const IdArray src, const IdArray dst, const int64_t num_samples_per_node,
    const int64_t k);

};  // namespace impl

};  // namespace sampling

};  // namespace dgl