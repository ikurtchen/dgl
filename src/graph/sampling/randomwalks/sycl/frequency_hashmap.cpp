/**
 *  Copyright (c) 2024 by Contributors
 * @file graph/sampling/randomwalks/sycl/frequency_hashmap.cpp
 * @brief frequency hashmap - used to select top-k frequency edges of each node
 */

#include <algorithm>
#include <sycl/sycl.hpp>
#include <tuple>
#include <utility>
#include <vector>
#include <cmath>

#include "../../../../runtime/sycl/sycl_common.h"
#include "../../../../array/sycl/sycl_utils.h"

namespace dgl {

using namespace dgl::sycl;

namespace sampling {

namespace impl {

template <typename IdxType>
class DeviceEdgeHashmap {
 public:
  struct EdgeItem {
    IdxType src;
    IdxType cnt;
  };
  DeviceEdgeHashmap() = delete;
  DeviceEdgeHashmap(
      int64_t num_dst, int64_t num_items_each_dst, IdxType* dst_unique_edges,
      EdgeItem* edge_hashmap)
      : _num_dst(num_dst),
        _num_items_each_dst(num_items_each_dst),
        _dst_unique_edges(dst_unique_edges),
        _edge_hashmap(edge_hashmap) {}

  IdxType InsertEdge(const IdxType& src, const IdxType& dst_idx) {
    IdxType start_off = dst_idx * _num_items_each_dst;
    IdxType pos = EdgeHash(src);
    IdxType delta = 1;
    IdxType old_cnt = static_cast<IdxType>(-1);
    while (true) {
      sycl::atomic_ref<IdxType, sycl::memory_order::relaxed,
                       sycl::memory_scope::device,
                       sycl::access::address_space::global_space>
          ref_src(_edge_hashmap[start_off + pos].src);
      IdxType expected = static_cast<IdxType>(-1);
      bool swapped = ref_src.compare_exchange_strong(expected, src);
      if (swapped || expected == src) {
        sycl::atomic_ref<IdxType, sycl::memory_order::relaxed,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            ref_cnt(_edge_hashmap[start_off + pos].cnt);
        old_cnt = ref_cnt.fetch_add(static_cast<IdxType>(1));
        if (swapped) {
          sycl::atomic_ref<IdxType, sycl::memory_order::relaxed,
                           sycl::memory_scope::device,
                           sycl::access::address_space::global_space>
              ref_dst(_dst_unique_edges[dst_idx]);
          ref_dst.fetch_add(static_cast<IdxType>(1));
        }
        break;
      }
      pos = EdgeHash(pos + delta);
      delta += 1;
    }
    return old_cnt;
  }

  IdxType GetDstCount(const IdxType& dst_idx) {
    return _dst_unique_edges[dst_idx];
  }

  IdxType GetEdgeCount(const IdxType& src, const IdxType& dst_idx) {
    IdxType start_off = dst_idx * _num_items_each_dst;
    IdxType pos = EdgeHash(src);
    IdxType delta = 1;
    while (_edge_hashmap[start_off + pos].src != src) {
      pos = EdgeHash(pos + delta);
      delta += 1;
    }
    return _edge_hashmap[start_off + pos].cnt;
  }

 private:
  int64_t _num_dst;
  int64_t _num_items_each_dst;
  IdxType* _dst_unique_edges;
  EdgeItem* _edge_hashmap;

  IdxType EdgeHash(const IdxType& id) const {
    return id % _num_items_each_dst;
  }
};

static int64_t _table_size(const int64_t num, const int64_t scale) {
  const int64_t next_pow2 = 1 << static_cast<int64_t>(1 + std::log2(num >> 1));
  return next_pow2 << scale;
}

template <typename IdxType>
class FrequencyHashmap {
 public:
  static constexpr int64_t kDefaultEdgeTableScale = 3;
  using EdgeItem = typename DeviceEdgeHashmap<IdxType>::EdgeItem;

  FrequencyHashmap() = delete;
  FrequencyHashmap(
      int64_t num_dst, int64_t num_items_each_dst, DGLContext ctx,
      sycl::queue& queue, int64_t edge_table_scale = kDefaultEdgeTableScale) {
    _ctx = ctx;
    _queue = &queue;
    num_items_each_dst = _table_size(num_items_each_dst, edge_table_scale);
    auto device = dgl::runtime::DeviceAPI::Get(_ctx);
    auto dst_unique_edges = static_cast<IdxType*>(
        device->AllocWorkspace(_ctx, (num_dst) * sizeof(IdxType)));
    auto edge_hashmap = static_cast<EdgeItem*>(device->AllocWorkspace(
        _ctx, (num_dst * num_items_each_dst) * sizeof(EdgeItem)));

    queue.memset(dst_unique_edges, 0, (num_dst) * sizeof(IdxType));

    constexpr int BLOCK_SIZE = 256;
    constexpr int TILE_SIZE = BLOCK_SIZE * 8;
    auto nb = (num_dst * num_items_each_dst + TILE_SIZE - 1) / TILE_SIZE;
    SYCL_KERNEL_CALL(
        (_init_edge_table<IdxType, BLOCK_SIZE, TILE_SIZE>), nb, BLOCK_SIZE, 0,
        queue, edge_hashmap, (num_dst * num_items_each_dst), item);

    _device_edge_hashmap = new DeviceEdgeHashmap<IdxType>(
        num_dst, num_items_each_dst, dst_unique_edges, edge_hashmap);
    _dst_unique_edges = dst_unique_edges;
    _edge_hashmap = edge_hashmap;
  }

  ~FrequencyHashmap() {
    auto device = dgl::runtime::DeviceAPI::Get(_ctx);
    delete _device_edge_hashmap;
    _device_edge_hashmap = nullptr;
    device->FreeWorkspace(_ctx, _dst_unique_edges);
    _dst_unique_edges = nullptr;
    device->FreeWorkspace(_ctx, _edge_hashmap);
    _edge_hashmap = nullptr;
  }

  std::tuple<IdArray, IdArray, IdArray> Topk(
      const IdxType* src_data, const IdxType* dst_data, DGLDataType dtype,
      const int64_t num_edges, const int64_t num_edges_per_node,
      const int64_t num_pick) {
    using Idx64Type = int64_t;
    const int64_t num_dst_nodes = (num_edges / num_edges_per_node);
    constexpr int BLOCK_SIZE = 256;
    constexpr int TILE_SIZE = BLOCK_SIZE * 32;
    auto device = dgl::runtime::DeviceAPI::Get(_ctx);
    auto edges_nb = (num_edges + TILE_SIZE - 1) / TILE_SIZE;
    const IdxType num_edge_blocks = static_cast<IdxType>(edges_nb);
    IdxType num_unique_edges = 0;

    bool* is_first_position = static_cast<bool*>(
        device->AllocWorkspace(_ctx, sizeof(bool) * (num_edges)));
    _queue->memset(is_first_position, 0, sizeof(bool) * (num_edges));

    auto edge_blocks_prefix_data = static_cast<IdxType*>(device->AllocWorkspace(
        _ctx, 2 * sizeof(IdxType) * (num_edge_blocks + 1)));
    IdxType* edge_blocks_prefix = edge_blocks_prefix_data;
    IdxType* edge_blocks_prefix_alternate =
        (edge_blocks_prefix_data + (num_edge_blocks + 1));

    auto num_unique_each_node_data = static_cast<IdxType*>(
        device->AllocWorkspace(_ctx, 3 * sizeof(IdxType) * (num_dst_nodes + 1)));
    IdxType* num_unique_each_node = num_unique_each_node_data;
    IdxType* num_unique_each_node_alternate =
        (num_unique_each_node_data + (num_dst_nodes + 1));
    IdxType* unique_output_offsets =
        (num_unique_each_node_data + 2 * (num_dst_nodes + 1));

    SYCL_KERNEL_CALL(
        (_count_frequency<IdxType, BLOCK_SIZE, TILE_SIZE>), edges_nb, BLOCK_SIZE, 0,
        *_queue, src_data, num_edges, num_edges_per_node, edge_blocks_prefix,
        is_first_position, *_device_edge_hashmap, item);

    std::vector<IdxType> host_prefix(num_edge_blocks + 1);
    device->CopyDataFromTo(
        edge_blocks_prefix, 0, host_prefix.data(), 0,
        (num_edge_blocks + 1) * sizeof(IdxType), _ctx,
        DGLContext{kDGLCPU, 0}, dtype);
    device->StreamSync(_ctx, *_queue);

    IdxType running = 0;
    for (IdxType i = 0; i <= num_edge_blocks; i++) {
      IdxType val = host_prefix[i];
      host_prefix[i] = running;
      running += val;
    }
    device->CopyDataFromTo(
        host_prefix.data(), 0, edge_blocks_prefix_alternate, 0,
        (num_edge_blocks + 1) * sizeof(IdxType), DGLContext{kDGLCPU, 0}, _ctx, dtype);
    device->StreamSync(_ctx, *_queue);
    std::swap(edge_blocks_prefix, edge_blocks_prefix_alternate);

    num_unique_edges = running;

    auto unique_src_edges_data = static_cast<IdxType*>(
        device->AllocWorkspace(_ctx, 2 * sizeof(IdxType) * (num_unique_edges)));
    IdxType* unique_src_edges = unique_src_edges_data;
    IdxType* unique_src_edges_alternate =
        unique_src_edges_data + num_unique_edges;

    auto unique_frequency_data = static_cast<Idx64Type*>(
        device->AllocWorkspace(_ctx, 2 * sizeof(Idx64Type) * (num_unique_edges)));
    Idx64Type* unique_frequency = unique_frequency_data;
    Idx64Type* unique_frequency_alternate =
        unique_frequency_data + num_unique_edges;

    SYCL_KERNEL_CALL(
        (_compact_frequency<IdxType, Idx64Type, BLOCK_SIZE, TILE_SIZE>),
        edges_nb, BLOCK_SIZE, 0, *_queue, src_data, dst_data, num_edges,
        num_edges_per_node, edge_blocks_prefix, is_first_position,
        num_unique_each_node, unique_src_edges, unique_frequency,
        *_device_edge_hashmap, item);

    std::vector<IdxType> host_num_unique(num_dst_nodes + 1);
    device->CopyDataFromTo(
        num_unique_each_node, 0, host_num_unique.data(), 0,
        (num_dst_nodes + 1) * sizeof(IdxType), _ctx,
        DGLContext{kDGLCPU, 0}, dtype);
    device->StreamSync(_ctx, *_queue);

    running = 0;
    for (IdxType i = 0; i <= num_dst_nodes; i++) {
      IdxType val = host_num_unique[i];
      host_num_unique[i] = running;
      running += val;
    }
    device->CopyDataFromTo(
        host_num_unique.data(), 0, num_unique_each_node_alternate, 0,
        (num_dst_nodes + 1) * sizeof(IdxType), DGLContext{kDGLCPU, 0}, _ctx, dtype);
    device->StreamSync(_ctx, *_queue);

    std::vector<std::pair<Idx64Type, IdxType>> host_pairs(num_unique_edges);
    std::vector<Idx64Type> host_freq(num_unique_edges);
    std::vector<IdxType> host_src(num_unique_edges);
    device->CopyDataFromTo(
        unique_frequency, 0, host_freq.data(), 0,
        num_unique_edges * sizeof(Idx64Type), _ctx,
        DGLContext{kDGLCPU, 0}, DGLDataTypeTraits<Idx64Type>::dtype);
    device->CopyDataFromTo(
        unique_src_edges, 0, host_src.data(), 0,
        num_unique_edges * sizeof(IdxType), _ctx,
        DGLContext{kDGLCPU, 0}, dtype);
    device->StreamSync(_ctx, *_queue);

    for (int64_t i = 0; i < num_unique_edges; i++) {
      host_pairs[i] = {host_freq[i], host_src[i]};
    }
    std::sort(host_pairs.begin(), host_pairs.end(),
              [](const std::pair<Idx64Type, IdxType>& a,
                 const std::pair<Idx64Type, IdxType>& b) {
                return a.first > b.first;
              });

    for (int64_t i = 0; i < num_unique_edges; i++) {
      unique_frequency[i] = host_pairs[i].first;
      unique_src_edges[i] = host_pairs[i].second;
    }

    constexpr int NODE_TILE_SIZE = BLOCK_SIZE * 2;
    auto nodes_nb = (num_dst_nodes + NODE_TILE_SIZE - 1) / NODE_TILE_SIZE;
    SYCL_KERNEL_CALL(
        (_get_pick_num<IdxType, BLOCK_SIZE, NODE_TILE_SIZE>), nodes_nb, BLOCK_SIZE,
        0, *_queue, num_unique_each_node, num_pick, num_dst_nodes, item);

    device->CopyDataFromTo(
        num_unique_each_node, 0, host_num_unique.data(), 0,
        (num_dst_nodes + 1) * sizeof(IdxType), _ctx,
        DGLContext{kDGLCPU, 0}, dtype);
    device->StreamSync(_ctx, *_queue);

    running = 0;
    for (IdxType i = 0; i <= num_dst_nodes; i++) {
      IdxType val = host_num_unique[i];
      host_num_unique[i] = running;
      running += val;
    }
    device->CopyDataFromTo(
        host_num_unique.data(), 0, unique_output_offsets, 0,
        (num_dst_nodes + 1) * sizeof(IdxType), DGLContext{kDGLCPU, 0}, _ctx, dtype);
    device->StreamSync(_ctx, *_queue);

    IdxType num_output = running;

    IdArray res_src =
        IdArray::Empty({static_cast<int64_t>(num_output)}, dtype, _ctx);
    IdArray res_dst =
        IdArray::Empty({static_cast<int64_t>(num_output)}, dtype, _ctx);
    IdArray res_cnt =
        IdArray::Empty({static_cast<int64_t>(num_output)}, dtype, _ctx);
    SYCL_KERNEL_CALL(
        (_pick_data<IdxType, Idx64Type, BLOCK_SIZE, NODE_TILE_SIZE>), nodes_nb,
        BLOCK_SIZE, 0, *_queue, unique_frequency,
        unique_src_edges, num_unique_each_node_alternate, dst_data,
        num_edges_per_node, num_dst_nodes, num_edges, unique_output_offsets,
        res_src.Ptr<IdxType>(), res_dst.Ptr<IdxType>(), res_cnt.Ptr<IdxType>(),
        item);

    device->FreeWorkspace(_ctx, is_first_position);
    device->FreeWorkspace(_ctx, edge_blocks_prefix_data);
    device->FreeWorkspace(_ctx, num_unique_each_node_data);
    device->FreeWorkspace(_ctx, unique_src_edges_data);
    device->FreeWorkspace(_ctx, unique_frequency_data);

    return std::make_tuple(res_src, res_dst, res_cnt);
  }

 private:
  DGLContext _ctx;
  sycl::queue* _queue;
  DeviceEdgeHashmap<IdxType>* _device_edge_hashmap;
  IdxType* _dst_unique_edges;
  EdgeItem* _edge_hashmap;
};

namespace {

template <typename IdxType, int BLOCK_SIZE, int TILE_SIZE>
void _init_edge_table(void* edge_hashmap, int64_t edges_len,
                      sycl::nd_item<1> item) {
  using EdgeItem = typename DeviceEdgeHashmap<IdxType>::EdgeItem;
  auto edge_hashmap_t = static_cast<EdgeItem*>(edge_hashmap);
  int64_t start_idx = (item.get_group(0) * TILE_SIZE) + item.get_local_id(0);
  int64_t last_idx = start_idx + TILE_SIZE;
  for (int64_t idx = start_idx; idx < last_idx; idx += BLOCK_SIZE) {
    if (idx < edges_len) {
      EdgeItem* edge = (edge_hashmap_t + idx);
      edge->src = static_cast<IdxType>(-1);
      edge->cnt = static_cast<IdxType>(0);
    }
  }
}

template <typename IdxType, int BLOCK_SIZE, int TILE_SIZE>
void _count_frequency(
    const IdxType* src_data, const int64_t num_edges,
    const int64_t num_edges_per_node, IdxType* edge_blocks_prefix,
    bool* is_first_position, DeviceEdgeHashmap<IdxType> device_edge_hashmap,
    sycl::nd_item<1> item) {
  int64_t start_idx = (item.get_group(0) * TILE_SIZE) + item.get_local_id(0);
  int64_t last_idx = start_idx + TILE_SIZE;

  IdxType count = 0;
  for (int64_t idx = start_idx; idx < last_idx; idx += BLOCK_SIZE) {
    if (idx < num_edges) {
      IdxType src = src_data[idx];
      if (src == static_cast<IdxType>(-1)) {
        continue;
      }
      IdxType dst_idx = (idx / num_edges_per_node);
      if (device_edge_hashmap.InsertEdge(src, dst_idx) == 0) {
        is_first_position[idx] = true;
        ++count;
      }
    }
  }

  IdxType sum = sycl::reduce_over_group(item.get_group(), count, sycl::plus<IdxType>());
  if (item.get_local_id(0) == 0) {
    edge_blocks_prefix[item.get_group(0)] = sum;
    if (item.get_group(0) == 0) {
      edge_blocks_prefix[item.get_group_range(0)] = 0;
    }
  }
}

template <typename IdxType, typename Idx64Type, int BLOCK_SIZE, int TILE_SIZE>
void _compact_frequency(
    const IdxType* src_data, const IdxType* dst_data, const int64_t num_edges,
    const int64_t num_edges_per_node, const IdxType* edge_blocks_prefix,
    const bool* is_first_position, IdxType* num_unique_each_node,
    IdxType* unique_src_edges, Idx64Type* unique_frequency,
    DeviceEdgeHashmap<IdxType> device_edge_hashmap,
    sycl::nd_item<1> item) {
  int64_t start_idx = (item.get_group(0) * TILE_SIZE) + item.get_local_id(0);
  int64_t last_idx = start_idx + TILE_SIZE;
  const IdxType block_offset = edge_blocks_prefix[item.get_group(0)];

  for (int64_t idx = start_idx; idx < last_idx; idx += BLOCK_SIZE) {
    if (idx < num_edges) {
      IdxType src = src_data[idx];
      IdxType dst_idx = (idx / num_edges_per_node);
      if (idx % num_edges_per_node == 0) {
        num_unique_each_node[dst_idx] =
            device_edge_hashmap.GetDstCount(dst_idx);
      }
      IdxType flag = (is_first_position[idx] == true) ? 1 : 0;

      IdxType exclusive_offset =
          sycl::exclusive_scan_over_group(item.get_group(), flag, sycl::plus<IdxType>());
      item.barrier(sycl::access::fence_space::local_space);

      if (is_first_position[idx] == true) {
        const IdxType pos = (block_offset + exclusive_offset);
        unique_src_edges[pos] = src;
        if (sizeof(IdxType) != sizeof(Idx64Type) &&
            sizeof(IdxType) == 4) {
          unique_frequency[pos] =
              ((static_cast<Idx64Type>(num_edges / num_edges_per_node - dst_idx)
                << 32) |
               device_edge_hashmap.GetEdgeCount(src, dst_idx));
        } else {
          unique_frequency[pos] =
              device_edge_hashmap.GetEdgeCount(src, dst_idx);
        }
      }
    }
  }
}

template <typename IdxType, int BLOCK_SIZE, int TILE_SIZE>
void _get_pick_num(
    IdxType* num_unique_each_node, const int64_t num_pick,
    const int64_t num_dst_nodes, sycl::nd_item<1> item) {
  int64_t start_idx = (item.get_group(0) * TILE_SIZE) + item.get_local_id(0);
  int64_t last_idx = start_idx + TILE_SIZE;
  for (int64_t idx = start_idx; idx < last_idx; idx += BLOCK_SIZE) {
    if (idx < num_dst_nodes) {
      IdxType& num_unique = num_unique_each_node[idx];
      num_unique = sycl::min(num_unique, static_cast<IdxType>(num_pick));
    }
  }
}

template <typename IdxType, typename Idx64Type, int BLOCK_SIZE, int TILE_SIZE>
void _pick_data(
    const Idx64Type* unique_frequency, const IdxType* unique_src_edges,
    const IdxType* unique_input_offsets, const IdxType* dst_data,
    const int64_t num_edges_per_node, const int64_t num_dst_nodes,
    const int64_t num_edges, const IdxType* unique_output_offsets,
    IdxType* output_src, IdxType* output_dst, IdxType* output_frequency,
    sycl::nd_item<1> item) {
  int64_t start_idx = (item.get_group(0) * TILE_SIZE) + item.get_local_id(0);
  int64_t last_idx = start_idx + TILE_SIZE;

  for (int64_t idx = start_idx; idx < last_idx; idx += BLOCK_SIZE) {
    if (idx < num_dst_nodes) {
      const int64_t dst_pos = (idx * num_edges_per_node);
      const IdxType dst = dst_data[dst_pos];
      const IdxType last_output_offset = unique_output_offsets[idx + 1];
      for (IdxType output_idx = unique_output_offsets[idx],
                   input_idx = unique_input_offsets[idx];
           output_idx < last_output_offset; ++output_idx, ++input_idx) {
        output_src[output_idx] = unique_src_edges[input_idx];
        output_dst[output_idx] = dst;
        output_frequency[output_idx] =
            static_cast<IdxType>(unique_frequency[input_idx]);
      }
    }
  }
}

}  // namespace

template class FrequencyHashmap<int64_t>;
template class FrequencyHashmap<int32_t>;

};  // namespace impl

};  // namespace sampling

};  // namespace dgl