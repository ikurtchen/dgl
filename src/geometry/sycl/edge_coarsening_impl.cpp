/**
 *  Copyright (c) 2024 by Contributors
 * @file geometry/sycl/edge_coarsening_impl.cpp
 * @brief Edge coarsening SYCL implementation
 */
#include <dgl/array.h>
#include <dgl/random.h>
#include <dmlc/thread_local.h>

#include <cstdint>

#include "../../array/sycl/sycl_utils.h"
#include "../../runtime/sycl/sycl_common.h"
#include "../geometry_op.h"

#define BLOCKS(N, T) (N + T - 1) / T

namespace dgl {
namespace geometry {
namespace impl {

constexpr float BLUE_P = 0.53406;
constexpr int BLUE = -1;
constexpr int RED = -2;
constexpr int EMPTY_IDX = -1;

using dgl::sycl::FindNumThreads;
using dgl::sycl::FindNumBlocks;
using dgl::sycl::SYCL_KERNEL_CALL;

void init_done_kernel(bool* done_d, sycl::nd_item<1>) {
  *done_d = true;
}

void generate_uniform_kernel(
    float* ret_values, size_t num, uint64_t seed, sycl::nd_item<1> item) {
  size_t id = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  if (id < num) {
    uint64_t pcg_state = seed + id;
    pcg_state = pcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xorshifted = ((pcg_state >> 18u) ^ pcg_state) >> 27u;
    uint32_t rot = pcg_state >> 59u;
    uint32_t rnd = (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    ret_values[id] = (rnd >> 8) * 0x1.0p-24f;
  }
}

template <typename IdType>
void colorize_kernel(
    const float* prop, int64_t num_elem, IdType* result, bool* done_d,
    sycl::nd_item<1> item) {
  const IdType idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  if (idx < num_elem) {
    if (result[idx] < 0) {
      result[idx] = (prop[idx] > BLUE_P) ? RED : BLUE;
      *done_d = false;
    }
  }
}

template <typename FloatType, typename IdType>
void weighted_propose_kernel(
    const IdType* indptr, const IdType* indices, const FloatType* weights,
    int64_t num_elem, IdType* proposal, IdType* result,
    sycl::nd_item<1> item) {
  const IdType idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  if (idx < num_elem) {
    if (result[idx] != BLUE) return;

    bool has_unmatched_neighbor = false;
    FloatType weight_max = 0.;
    IdType v_max = EMPTY_IDX;

    for (IdType i = indptr[idx]; i < indptr[idx + 1]; ++i) {
      auto v = indices[i];

      if (result[v] < 0) has_unmatched_neighbor = true;
      if (result[v] == RED && weights[i] >= weight_max) {
        v_max = v;
        weight_max = weights[i];
      }
    }

    proposal[idx] = v_max;
    if (!has_unmatched_neighbor) result[idx] = idx;
  }
}

template <typename FloatType, typename IdType>
void weighted_respond_kernel(
    const IdType* indptr, const IdType* indices, const FloatType* weights,
    int64_t num_elem, IdType* proposal, IdType* result,
    sycl::nd_item<1> item) {
  const IdType idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  if (idx < num_elem) {
    if (result[idx] != RED) return;

    bool has_unmatched_neighbors = false;
    IdType v_max = -1;
    FloatType weight_max = 0.;

    for (IdType i = indptr[idx]; i < indptr[idx + 1]; ++i) {
      auto v = indices[i];

      if (result[v] < 0) {
        has_unmatched_neighbors = true;
      }
      if (result[v] == BLUE && proposal[v] == idx && weights[i] >= weight_max) {
        v_max = v;
        weight_max = weights[i];
      }
    }
    if (v_max >= 0) {
      result[v_max] = sycl::min(idx, v_max);
      result[idx] = sycl::min(idx, v_max);
    }

    if (!has_unmatched_neighbors) result[idx] = idx;
  }
}

template <typename IdType>
bool Colorize(
    IdType* result_data, int64_t num_nodes, float* const prop, bool* done_d,
    runtime::DeviceAPI* device, DGLContext ctx, sycl::queue& queue) {
  SYCL_KERNEL_CALL(
      init_done_kernel, 1, 1, 0, queue, done_d, item);

  uint64_t seed = dgl::RandomEngine::ThreadLocal()->RandInt(UINT64_MAX);
  auto num_threads = FindNumThreads(num_nodes);
  auto num_blocks = FindNumBlocks(BLOCKS(num_nodes, num_threads), 0x7FFFFFFF);
  SYCL_KERNEL_CALL(
      generate_uniform_kernel, num_blocks, num_threads, 0, queue, prop,
      num_nodes, seed, item);

  SYCL_KERNEL_CALL(
      colorize_kernel, num_blocks, num_threads, 0, queue, prop, num_nodes,
      result_data, done_d, item);

  bool done_h = false;
  device->CopyDataFromTo(
      done_d, 0, &done_h, 0, sizeof(done_h), ctx,
      DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<bool>::dtype);
  device->StreamSync(ctx, queue);
  return done_h;
}

template <DGLDeviceType XPU, typename FloatType, typename IdType>
void WeightedNeighborMatching(
    const aten::CSRMatrix& csr, const NDArray weight, IdArray result) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const auto& ctx = result->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  device->SetDevice(ctx);

  const int64_t num_nodes = result->shape[0];
  IdArray proposal = aten::Full(-1, num_nodes, sizeof(IdType) * 8, ctx);

  IdType* indptr_data = static_cast<IdType*>(csr.indptr->data);
  IdType* indices_data = static_cast<IdType*>(csr.indices->data);
  IdType* result_data = static_cast<IdType*>(result->data);
  IdType* proposal_data = static_cast<IdType*>(proposal->data);
  FloatType* weight_data = static_cast<FloatType*>(weight->data);

  float* prop = static_cast<float*>(
      device->AllocWorkspace(ctx, num_nodes * sizeof(float)));

  bool* done_d = static_cast<bool*>(
      device->AllocWorkspace(ctx, sizeof(bool)));

  auto num_threads = FindNumThreads(num_nodes);
  auto num_blocks = FindNumBlocks(BLOCKS(num_nodes, num_threads), 0x7FFFFFFF);
  while (!Colorize<IdType>(result_data, num_nodes, prop, done_d, device, ctx, queue)) {
    SYCL_KERNEL_CALL(
        weighted_propose_kernel, num_blocks, num_threads, 0, queue,
        indptr_data, indices_data, weight_data, num_nodes, proposal_data,
        result_data, item);
    SYCL_KERNEL_CALL(
        weighted_respond_kernel, num_blocks, num_threads, 0, queue,
        indptr_data, indices_data, weight_data, num_nodes, proposal_data,
        result_data, item);
  }
  device->FreeWorkspace(ctx, done_d);
  device->FreeWorkspace(ctx, prop);
}
template void WeightedNeighborMatching<kDGLSYCL, float, int32_t>(
    const aten::CSRMatrix& csr, const NDArray weight, IdArray result);
template void WeightedNeighborMatching<kDGLSYCL, float, int64_t>(
    const aten::CSRMatrix& csr, const NDArray weight, IdArray result);
template void WeightedNeighborMatching<kDGLSYCL, double, int32_t>(
    const aten::CSRMatrix& csr, const NDArray weight, IdArray result);
template void WeightedNeighborMatching<kDGLSYCL, double, int64_t>(
    const aten::CSRMatrix& csr, const NDArray weight, IdArray result);

template <DGLDeviceType XPU, typename IdType>
void NeighborMatching(const aten::CSRMatrix& csr, IdArray result) {
  const int64_t num_edges = csr.indices->shape[0];
  const auto& ctx = result->ctx;
  auto device = runtime::DeviceAPI::Get(ctx);
  device->SetDevice(ctx);

  auto& queue = runtime::getCurrentSYCLQueue();
  NDArray weight = NDArray::Empty(
      {num_edges}, DGLDataType{kDGLFloat, sizeof(float) * 8, 1}, ctx);
  float* weight_data = static_cast<float*>(weight->data);
  uint64_t seed = dgl::RandomEngine::ThreadLocal()->RandInt(UINT64_MAX);
  auto num_threads = FindNumThreads(num_edges);
  auto num_blocks = FindNumBlocks(BLOCKS(num_edges, num_threads), 0x7FFFFFFF);
  SYCL_KERNEL_CALL(
      generate_uniform_kernel, num_blocks, num_threads, 0, queue, weight_data,
      num_edges, seed, item);

  WeightedNeighborMatching<XPU, float, IdType>(csr, weight, result);
}
template void NeighborMatching<kDGLSYCL, int32_t>(
    const aten::CSRMatrix& csr, IdArray result);
template void NeighborMatching<kDGLSYCL, int64_t>(
    const aten::CSRMatrix& csr, IdArray result);

}  // namespace impl
}  // namespace geometry
}  // namespace dgl