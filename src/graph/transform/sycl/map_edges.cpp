/**
 *  Copyright 2024 Contributors
 *
 * @file graph/transform/sycl/map_edges.cpp
 * @brief SYCL implementation for mapping edge endpoint ids.
 *
 * Ported from src/graph/transform/cuda/cuda_map_edges.cuh.
 * The 2D grid (dim.y=2) dispatches y=0 to src mapping, y=1 to dst mapping.
 */

#include <dgl/runtime/c_runtime_api.h>
#include <dgl/base_heterograph.h>

#include <sycl/sycl.hpp>

#include <algorithm>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "../../../runtime/sycl/sycl_common.h"

using namespace dgl::aten;
using namespace dgl::runtime;

namespace dgl {
namespace transform {
namespace sycl {

namespace {

template <typename IdType>
inline size_t RoundUpDiv(const IdType num, const size_t divisor) {
  return static_cast<size_t>(num / divisor) + (num % divisor == 0 ? 0 : 1);
}

template <typename IdType>
inline IdType RoundUp(const IdType num, const size_t unit) {
  return RoundUpDiv(num, unit) * unit;
}

template <typename IdType, int BLOCK_SIZE, IdType TILE_SIZE>
void map_vertex_ids(
    const IdType* const global, IdType* const new_global,
    const IdType num_vertices, const IdType* const local_map,
    const IdType map_size, sycl::nd_item<1> item) {
  const IdType tile_start = TILE_SIZE * item.get_group(0);
  const IdType tile_end = sycl::min(TILE_SIZE * (item.get_group(0) + 1), num_vertices);

  for (IdType idx = item.get_local_id(0) + tile_start; idx < tile_end;
       idx += BLOCK_SIZE) {
    const IdType g = global[idx];
    new_global[idx] = (g >= 0 && g < map_size) ? local_map[g] : IdType(-1);
  }
}

template <typename IdType, int BLOCK_SIZE, IdType TILE_SIZE>
void map_edge_ids(
    const IdType* const global_srcs_device,
    IdType* const new_global_srcs_device,
    const IdType* const global_dsts_device,
    IdType* const new_global_dsts_device, const IdType num_edges,
    const IdType* const src_local_map, const IdType src_map_size,
    const IdType* const dst_local_map, const IdType dst_map_size,
    sycl::nd_item<2> item) {
  if (item.get_group(1) == 0) {
    map_vertex_ids<IdType, BLOCK_SIZE, TILE_SIZE>(
        global_srcs_device, new_global_srcs_device, num_edges,
        src_local_map, src_map_size, item);
  } else {
    map_vertex_ids<IdType, BLOCK_SIZE, TILE_SIZE>(
        global_dsts_device, new_global_dsts_device, num_edges,
        dst_local_map, dst_map_size, item);
  }
}

}  // namespace

template <typename IdType>
std::tuple<std::vector<IdArray>, std::vector<IdArray>> MapEdges(
    HeteroGraphPtr graph, const std::vector<EdgeArray>& edge_sets,
    const std::vector<IdArray>& src_maps, const std::vector<IdArray>& dst_maps) {
  constexpr int BLOCK_SIZE = 128;
  constexpr IdType TILE_SIZE = 1024;

  const auto& ctx = graph->Context();
  auto& queue = runtime::getCurrentSYCLQueue();

  std::vector<IdArray> new_lhs;
  new_lhs.reserve(edge_sets.size());
  std::vector<IdArray> new_rhs;
  new_rhs.reserve(edge_sets.size());

  const int64_t num_edge_sets = static_cast<int64_t>(edge_sets.size());
  for (int64_t etype = 0; etype < num_edge_sets; ++etype) {
    const EdgeArray& edges = edge_sets[etype];
    if (edges.id.defined() && edges.src->shape[0] > 0) {
      const int64_t num_edges = edges.src->shape[0];

      new_lhs.emplace_back(NewIdArray(num_edges, ctx, sizeof(IdType) * 8));
      new_rhs.emplace_back(NewIdArray(num_edges, ctx, sizeof(IdType) * 8));

      const auto src_dst_types = graph->GetEndpointTypes(etype);
      const int src_type = src_dst_types.first;
      const int dst_type = src_dst_types.second;

      const size_t grid_y = 2;
      const size_t grid_x = RoundUpDiv(static_cast<IdType>(num_edges), TILE_SIZE);

      if (grid_x > 0) {
        queue.submit([&](sycl::handler& cgh) {
          cgh.parallel_for<
              map_edge_ids<IdType, BLOCK_SIZE, TILE_SIZE>>(
              sycl::nd_range<2>(
                  sycl::range<2>(grid_x * BLOCK_SIZE, grid_y),
                  sycl::range<2>(BLOCK_SIZE, 1)),
              [=](sycl::nd_item<2> item) {
                map_edge_ids<IdType, BLOCK_SIZE, TILE_SIZE>(
                    edges.src.Ptr<IdType>(), new_lhs.back().Ptr<IdType>(),
                    edges.dst.Ptr<IdType>(), new_rhs.back().Ptr<IdType>(),
                    static_cast<IdType>(num_edges),
                    static_cast<const IdType*>(src_maps[src_type]->data),
                    static_cast<IdType>(src_maps[src_type]->shape[0]),
                    static_cast<const IdType*>(dst_maps[dst_type]->data),
                    static_cast<IdType>(dst_maps[dst_type]->shape[0]),
                    item);
              });
        });
      }
    } else {
      new_lhs.emplace_back(
          aten::NullArray(DGLDataType{kDGLInt, sizeof(IdType) * 8, 1}, ctx));
      new_rhs.emplace_back(
          aten::NullArray(DGLDataType{kDGLInt, sizeof(IdType) * 8, 1}, ctx));
    }
  }

  return std::tuple<std::vector<IdArray>, std::vector<IdArray>>(
      std::move(new_lhs), std::move(new_rhs));
}

template std::tuple<std::vector<IdArray>, std::vector<IdArray>>
MapEdges<int32_t>(
    HeteroGraphPtr graph, const std::vector<EdgeArray>& edge_sets,
    const std::vector<IdArray>& src_maps, const std::vector<IdArray>& dst_maps);

template std::tuple<std::vector<IdArray>, std::vector<IdArray>>
MapEdges<int64_t>(
    HeteroGraphPtr graph, const std::vector<EdgeArray>& edge_sets,
    const std::vector<IdArray>& src_maps, const std::vector<IdArray>& dst_maps);

}  // namespace sycl
}  // namespace transform
}  // namespace dgl