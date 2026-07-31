/**
 *  Copyright (c) 2024 by Contributors
 * @file array/sycl/spmat_csr_ops.cpp
 * @brief CSR operator SYCL implementation
 */
#include <dgl/array.h>

#include <oneapi/dpl/execution>
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/iterator>

#include <cmath>
#include <numeric>
#include <unordered_set>
#include <vector>

#include "../../runtime/sycl/sycl_common.h"
#include "./sycl_utils.h"

namespace dgl {

using runtime::NDArray;
using namespace dgl::sycl;

namespace aten {
namespace sycl {

///////////////////////////// CSRHasDuplicate /////////////////////////////

template <typename IdType>
void _SegmentHasNoDuplicate(
    const IdType* indptr, const IdType* indices, int64_t num_rows,
    int8_t* flags, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < num_rows) {
    bool f = true;
    for (IdType i = indptr[tx] + 1; f && i < indptr[tx + 1]; ++i) {
      f = (indices[i - 1] != indices[i]);
    }
    flags[tx] = static_cast<int8_t>(f);
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
bool CSRHasDuplicate(CSRMatrix csr) {
  if (!csr.sorted) csr = CSRSort(csr);
  const auto& ctx = csr.indptr->ctx;
  auto& queue = runtime::getCurrentSYCLQueue();
  auto device = runtime::DeviceAPI::Get(ctx);

  int8_t* flags =
      static_cast<int8_t*>(device->AllocWorkspace(ctx, csr.num_rows));
  const int nt = dgl::sycl::FindNumThreads(csr.num_rows);
  const int nb = (csr.num_rows + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_SegmentHasNoDuplicate<IdType>), nb, nt, 0, queue,
      csr.indptr.Ptr<IdType>(), csr.indices.Ptr<IdType>(), csr.num_rows, flags,
      item);

  auto policy = oneapi::dpl::execution::make_device_policy(queue);
  int8_t min_val = oneapi::dpl::reduce(
      policy, flags, flags + csr.num_rows, static_cast<int8_t>(1),
      oneapi::dpl::minimum<int8_t>());
  device->FreeWorkspace(ctx, flags);
  return min_val != 1;
}

template bool CSRHasDuplicate<kDGLSYCL, int32_t>(CSRMatrix csr);
template bool CSRHasDuplicate<kDGLSYCL, int64_t>(CSRMatrix csr);

///////////////////////////// CSRGetRowNNZ /////////////////////////////

template <DGLDeviceType XPU, typename IdType>
int64_t CSRGetRowNNZ(CSRMatrix csr, int64_t row) {
  const IdType cur = aten::IndexSelect<IdType>(csr.indptr, row);
  const IdType next = aten::IndexSelect<IdType>(csr.indptr, row + 1);
  return next - cur;
}

template int64_t CSRGetRowNNZ<kDGLSYCL, int32_t>(CSRMatrix, int64_t);
template int64_t CSRGetRowNNZ<kDGLSYCL, int64_t>(CSRMatrix, int64_t);

template <typename IdType>
void _CSRGetRowNNZKernel(
    const IdType* vid, const IdType* indptr, IdType* out, int64_t length,
    sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  int stride_x = item.get_global_range(0);
  while (tx < length) {
    const IdType vv = vid[tx];
    out[tx] = indptr[vv + 1] - indptr[vv];
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
NDArray CSRGetRowNNZ(CSRMatrix csr, NDArray rows) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const auto len = rows->shape[0];
  const IdType* vid_data = rows.Ptr<IdType>();
  const IdType* indptr_data =
      static_cast<IdType*>(csr.indptr->data);
  NDArray rst = NDArray::Empty({len}, rows->dtype, rows->ctx);
  IdType* rst_data = static_cast<IdType*>(rst->data);
  const int nt = dgl::sycl::FindNumThreads(len);
  const int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_CSRGetRowNNZKernel<IdType>), nb, nt, 0, queue, vid_data, indptr_data,
      rst_data, len, item);
  return rst;
}

template NDArray CSRGetRowNNZ<kDGLSYCL, int32_t>(CSRMatrix, NDArray);
template NDArray CSRGetRowNNZ<kDGLSYCL, int64_t>(CSRMatrix, NDArray);

////////////////////////// CSRGetRowColumnIndices //////////////////////////////

template <DGLDeviceType XPU, typename IdType>
NDArray CSRGetRowColumnIndices(CSRMatrix csr, int64_t row) {
  const int64_t len = CSRGetRowNNZ<XPU, IdType>(csr, row);
  const int64_t offset =
      aten::IndexSelect<IdType>(csr.indptr, row) * sizeof(IdType);
  return csr.indices.CreateView({len}, csr.indices->dtype, offset);
}

template NDArray CSRGetRowColumnIndices<kDGLSYCL, int32_t>(CSRMatrix, int64_t);
template NDArray CSRGetRowColumnIndices<kDGLSYCL, int64_t>(CSRMatrix, int64_t);

///////////////////////////// CSRGetRowData /////////////////////////////

template <DGLDeviceType XPU, typename IdType>
NDArray CSRGetRowData(CSRMatrix csr, int64_t row) {
  const int64_t len = CSRGetRowNNZ<XPU, IdType>(csr, row);
  const int64_t offset =
      aten::IndexSelect<IdType>(csr.indptr, row) * sizeof(IdType);
  if (aten::CSRHasData(csr))
    return csr.data.CreateView({len}, csr.data->dtype, offset);
  else
    return aten::Range(
        offset, offset + len, csr.indptr->dtype.bits, csr.indptr->ctx);
}

template NDArray CSRGetRowData<kDGLSYCL, int32_t>(CSRMatrix, int64_t);
template NDArray CSRGetRowData<kDGLSYCL, int64_t>(CSRMatrix, int64_t);

///////////////////////////// CSRSliceRows /////////////////////////////

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, int64_t start, int64_t end) {
  const int64_t num_rows = end - start;
  const IdType st_pos = aten::IndexSelect<IdType>(csr.indptr, start);
  const IdType ed_pos = aten::IndexSelect<IdType>(csr.indptr, end);
  const IdType nnz = ed_pos - st_pos;
  IdArray ret_indptr = aten::IndexSelect(csr.indptr, start, end + 1) - st_pos;
  IdArray ret_indices = csr.indices.CreateView(
      {nnz}, csr.indices->dtype, st_pos * sizeof(IdType));
  IdArray ret_data;
  if (CSRHasData(csr))
    ret_data =
        csr.data.CreateView({nnz}, csr.data->dtype, st_pos * sizeof(IdType));
  else
    ret_data =
        aten::Range(st_pos, ed_pos, csr.indptr->dtype.bits, csr.indptr->ctx);
  return CSRMatrix(
      num_rows, csr.num_cols, ret_indptr, ret_indices, ret_data, csr.sorted);
}

template CSRMatrix CSRSliceRows<kDGLSYCL, int32_t>(CSRMatrix, int64_t, int64_t);
template CSRMatrix CSRSliceRows<kDGLSYCL, int64_t>(CSRMatrix, int64_t, int64_t);

// Device-inline _UpperBound equivalent for use inside SYCL kernels
template <typename IdType>
inline IdType _UpperBound(const IdType* A, int64_t n, IdType x) {
  IdType l = 0, r = n, m = 0;
  while (l < r) {
    m = l + (r - l) / 2;
    if (x >= A[m]) {
      l = m + 1;
    } else {
      r = m;
    }
  }
  return l;
}

template <typename IdType, typename DType>
void _SegmentCopyKernel(
    const IdType* indptr, const DType* data, const IdType* row, int64_t length,
    int64_t n_row, const IdType* out_indptr, DType* out_data,
    sycl::nd_item<1> item) {
  IdType tx = static_cast<IdType>(item.get_group(0)) * item.get_local_range(0) +
              item.get_local_id(0);
  const int stride_x = item.get_group_range(0) * item.get_local_range(0);
  while (tx < length) {
    IdType rpos = _UpperBound(out_indptr, n_row, tx) - 1;
    IdType rofs = tx - out_indptr[rpos];
    const IdType u = row[rpos];
    out_data[tx] = data ? data[indptr[u] + rofs] : indptr[u] + rofs;
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceRows(CSRMatrix csr, NDArray rows) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const int64_t len = rows->shape[0];
  IdArray ret_indptr = aten::CumSum(aten::CSRGetRowNNZ(csr, rows), true);
  const int64_t nnz = aten::IndexSelect<IdType>(ret_indptr, len);

  const int nt = 256;
  const int nb = (nnz + nt - 1) / nt;

  IdArray ret_indices = NDArray::Empty({nnz}, csr.indptr->dtype, rows->ctx);

  const IdType* indptr_data =
      static_cast<IdType*>(csr.indptr->data);
  const IdType* indices_data =
      static_cast<IdType*>(csr.indices->data);
  const IdType* data_data =
      CSRHasData(csr) ? static_cast<IdType*>(csr.data->data) : nullptr;

  SYCL_KERNEL_CALL(
      (_SegmentCopyKernel<IdType, IdType>), nb, nt, 0, queue, indptr_data,
      indices_data, rows.Ptr<IdType>(), nnz, len, ret_indptr.Ptr<IdType>(),
      ret_indices.Ptr<IdType>(), item);

  IdArray ret_data = NDArray::Empty({nnz}, csr.indptr->dtype, rows->ctx);
  SYCL_KERNEL_CALL(
      (_SegmentCopyKernel<IdType, IdType>), nb, nt, 0, queue, indptr_data,
      data_data, rows.Ptr<IdType>(), nnz, len, ret_indptr.Ptr<IdType>(),
      ret_data.Ptr<IdType>(), item);
  return CSRMatrix(
      len, csr.num_cols, ret_indptr, ret_indices, ret_data, csr.sorted);
}

template CSRMatrix CSRSliceRows<kDGLSYCL, int32_t>(CSRMatrix, NDArray);
template CSRMatrix CSRSliceRows<kDGLSYCL, int64_t>(CSRMatrix, NDArray);

///////////////////////////// CSRGetDataAndIndices /////////////////////////////

template <typename IdType>
void _SegmentMaskKernel(
    const IdType* indptr, const IdType* indices, const IdType* row,
    const IdType* col, int64_t row_stride, int64_t col_stride, int64_t length,
    IdType* mask, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < length) {
    int rpos = tx * row_stride, cpos = tx * col_stride;
    const IdType r = row[rpos], c = col[cpos];
    for (IdType i = indptr[r]; i < indptr[r + 1]; ++i) {
      if (indices[i] == c) {
        mask[i] = 1;
      }
    }
    tx += stride_x;
  }
}

template <typename IdType>
void _SortedSearchKernel(
    const IdType* hay, int64_t hay_size, const IdType* needles,
    int64_t num_needles, IdType* pos, sycl::nd_item<1> item) {
  int tx = item.get_global_id(0);
  const int stride_x = item.get_global_range(0);
  while (tx < num_needles) {
    const IdType ele = needles[tx];
    IdType lo = 0, hi = hay_size - 1;
    while (lo < hi) {
      IdType mid = (lo + hi) >> 1;
      if (hay[mid] <= ele) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    pos[tx] = (hay[hi] == ele) ? hi : hi - 1;
    tx += stride_x;
  }
}

template <DGLDeviceType XPU, typename IdType>
std::vector<NDArray> CSRGetDataAndIndices(
    CSRMatrix csr, NDArray row, NDArray col) {
  const auto rowlen = row->shape[0];
  const auto collen = col->shape[0];
  const auto len = std::max(rowlen, collen);
  if (len == 0) return {NullArray(), NullArray(), NullArray()};

  const auto& ctx = row->ctx;
  const auto nbits = row->dtype.bits;
  const int64_t nnz = csr.indices->shape[0];
  const int64_t row_stride = (rowlen == 1 && collen != 1) ? 0 : 1;
  const int64_t col_stride = (collen == 1 && rowlen != 1) ? 0 : 1;
  auto& queue = runtime::getCurrentSYCLQueue();

  const IdType* indptr_data =
      static_cast<IdType*>(csr.indptr->data);
  const IdType* indices_data =
      static_cast<IdType*>(csr.indices->data);

  IdArray mask = Full(0, nnz, nbits, ctx);
  const int nt = dgl::sycl::FindNumThreads(len);
  const int nb = (len + nt - 1) / nt;
  SYCL_KERNEL_CALL(
      (_SegmentMaskKernel<IdType>), nb, nt, 0, queue, indptr_data, indices_data,
      row.Ptr<IdType>(), col.Ptr<IdType>(), row_stride, col_stride, len,
      mask.Ptr<IdType>(), item);

  IdArray idx = AsNumBits(NonZero(mask), nbits);
  if (idx->shape[0] == 0)
    return {idx, idx, idx};

  IdArray ret_row = NewIdArray(idx->shape[0], ctx, nbits);
  const int nt2 = dgl::sycl::FindNumThreads(idx->shape[0]);
  const int nb2 = (idx->shape[0] + nt2 - 1) / nt2;
  SYCL_KERNEL_CALL(
      (_SortedSearchKernel<IdType>), nb2, nt2, 0, queue, indptr_data,
      csr.num_rows, idx.Ptr<IdType>(), idx->shape[0], ret_row.Ptr<IdType>(),
      item);

  IdArray ret_col = IndexSelect(csr.indices, idx);
  IdArray ret_data = CSRHasData(csr) ? IndexSelect(csr.data, idx) : idx;
  return {ret_row, ret_col, ret_data};
}

template std::vector<NDArray> CSRGetDataAndIndices<kDGLSYCL, int32_t>(
    CSRMatrix csr, NDArray rows, NDArray cols);
template std::vector<NDArray> CSRGetDataAndIndices<kDGLSYCL, int64_t>(
    CSRMatrix csr, NDArray rows, NDArray cols);

///////////////////////////// CSRSliceMatrix /////////////////////////////

int64_t _UpPower(int64_t numel) {
  uint64_t ret = 1 << static_cast<uint64_t>(std::log2(numel) + 1);
  return ret;
}

inline uint32_t _Hash32Shift(uint32_t key) {
  key = ~key + (key << 15);
  key = key ^ (key >> 12);
  key = key + (key << 2);
  key = key ^ (key >> 4);
  key = key * 2057;
  key = key ^ (key >> 16);
  return key;
}

inline uint64_t _Hash64Shift(uint64_t key) {
  key = (~key) + (key << 21);
  key = key ^ (key >> 24);
  key = (key + (key << 3)) + (key << 8);
  key = key ^ (key >> 14);
  key = (key + (key << 2)) + (key << 4);
  key = key ^ (key >> 28);
  key = key + (key << 31);
  return key;
}

template <typename IdType>
struct NodeQueryHashmap {
  NodeQueryHashmap() : kptr_(nullptr), capacity_(0) {}

  NodeQueryHashmap(IdType* Kptr, size_t numel)
      : kptr_(Kptr), capacity_(numel) {}

  void Insert(IdType key) {
    uint32_t delta = 1;
    uint32_t pos = Hash(key);

    sycl::atomic_ref<IdType, sycl::memory_order::relaxed,
                     sycl::memory_scope::device>
        aref(kptr_[pos]);
    IdType prev = kEmptyKey_;
    bool success = aref.compare_exchange_strong(prev, key);
    while (!success && prev != key) {
      pos = Hash(pos + delta);
      delta += 1;

      sycl::atomic_ref<IdType, sycl::memory_order::relaxed,
                       sycl::memory_scope::device>
          aref2(kptr_[pos]);
      prev = kEmptyKey_;
      success = aref2.compare_exchange_strong(prev, key);
    }
  }

  bool Query(IdType key) {
    uint32_t delta = 1;
    uint32_t pos = Hash(key);
    while (true) {
      if (kptr_[pos] == key) return true;
      if (kptr_[pos] == kEmptyKey_) return false;
      pos = Hash(pos + delta);
      delta += 1;
    }
  }

  uint32_t Hash(int32_t key) {
    return _Hash32Shift(static_cast<uint32_t>(key)) & (capacity_ - 1);
  }

  uint32_t Hash(uint32_t key) {
    return _Hash32Shift(key) & (capacity_ - 1);
  }

  uint32_t Hash(int64_t key) {
    return static_cast<uint32_t>(
               _Hash64Shift(static_cast<uint64_t>(key))) &
           (capacity_ - 1);
  }

  uint32_t Hash(uint64_t key) {
    return static_cast<uint32_t>(_Hash64Shift(key)) & (capacity_ - 1);
  }

  IdType kEmptyKey_{static_cast<IdType>(-1)};
  IdType* kptr_;
  uint32_t capacity_{0};
};

template <typename IdType, int WARP_SIZE, int BLOCK_WARPS, int TILE_SIZE>
void _SegmentMaskColKernel(
    const IdType* indptr, const IdType* indices, int64_t num_rows,
    IdType* hashmap_buffer, int64_t buffer_size, IdType* mask, IdType* count,
    sycl::nd_item<1> item) {
  int warp_id = item.get_local_id(0) / WARP_SIZE;
  int laneid = item.get_local_id(0) % WARP_SIZE;
  IdType out_row = item.get_group(0) * TILE_SIZE + warp_id;
  IdType last_row =
      sycl::min(static_cast<IdType>((item.get_group(0) + 1) * TILE_SIZE),
                static_cast<IdType>(num_rows));

  NodeQueryHashmap<IdType> hashmap(hashmap_buffer, buffer_size);

  while (out_row < last_row) {
    IdType local_count = 0;
    IdType in_row_start = indptr[out_row];
    IdType in_row_end = indptr[out_row + 1];
    for (int idx = in_row_start + laneid; idx < in_row_end; idx += WARP_SIZE) {
      bool is_in = hashmap.Query(indices[idx]);
      if (is_in) {
        local_count += 1;
        mask[idx] = 1;
      }
    }
    IdType reduce_count = sycl::reduce_over_group(
        item.get_sub_group(), local_count, sycl::plus<IdType>());
    if (laneid == 0) {
      count[out_row] = reduce_count;
    }
    out_row += BLOCK_WARPS;
  }
}

template <DGLDeviceType XPU, typename IdType>
CSRMatrix CSRSliceMatrix(
    CSRMatrix csr, runtime::NDArray rows, runtime::NDArray cols) {
  auto& queue = runtime::getCurrentSYCLQueue();
  const auto& ctx = rows->ctx;
  const auto& dtype = rows->dtype;
  const auto nbits = dtype.bits;
  const int64_t new_nrows = rows->shape[0];
  const int64_t new_ncols = cols->shape[0];

  if (new_nrows == 0 || new_ncols == 0)
    return CSRMatrix(
        new_nrows, new_ncols, Full(0, new_nrows + 1, nbits, ctx),
        NullArray(dtype, ctx), NullArray(dtype, ctx));

  csr = CSRSliceRows(csr, rows);

  if (csr.indices->shape[0] == 0)
    return CSRMatrix(
        new_nrows, new_ncols, Full(0, new_nrows + 1, nbits, ctx),
        NullArray(dtype, ctx), NullArray(dtype, ctx));

  IdArray mask = Full(0, csr.indices->shape[0], nbits, ctx);
  IdArray count = NewIdArray(csr.num_rows, ctx, nbits);
  if (csr.num_rows > 0) {
    _Fill(count.Ptr<IdType>(), csr.num_rows, IdType(0));
  }

  int64_t buffer_size = _UpPower(new_ncols) * 2;
  IdArray hashmap_buffer =
      Full(static_cast<IdType>(-1), buffer_size, nbits, ctx);

  {
    IdType* buf_ptr = hashmap_buffer.Ptr<IdType>();
    const IdType* key_ptr = cols.Ptr<IdType>();
    queue.submit([&](sycl::handler& cgh) {
      cgh.parallel_for(sycl::range<1>(new_ncols), [=](sycl::id<1> idx) {
        NodeQueryHashmap<IdType> h(buf_ptr, buffer_size);
        h.Insert(key_ptr[idx]);
      });
    });
  }

  const IdType* indptr_data =
      static_cast<IdType*>(csr.indptr->data);
  const IdType* indices_data =
      static_cast<IdType*>(csr.indices->data);

  const int64_t num_rows = csr.num_rows;
  constexpr int WARP_SIZE = 32;
  constexpr int TILE_SIZE = 16;
  constexpr int BLOCK_WARPS = SYCL_MAX_NUM_THREADS / WARP_SIZE;
  IdType nb = dgl::sycl::FindNumBlocks(
      (num_rows + TILE_SIZE - 1) / TILE_SIZE, 0x7FFFFFFF);
  const int nthrs = WARP_SIZE * BLOCK_WARPS;

  SYCL_KERNEL_CALL(
      (_SegmentMaskColKernel<IdType, WARP_SIZE, BLOCK_WARPS, TILE_SIZE>), nb,
      nthrs, 0, queue, indptr_data, indices_data, num_rows,
      hashmap_buffer.Ptr<IdType>(), buffer_size, mask.Ptr<IdType>(),
      count.Ptr<IdType>(), item);

  IdArray idx = AsNumBits(NonZero(mask), nbits);
  if (idx->shape[0] == 0)
    return CSRMatrix(
        new_nrows, new_ncols, Full(0, new_nrows + 1, nbits, ctx),
        NullArray(dtype, ctx), NullArray(dtype, ctx));

  IdArray ret_indptr = CumSum(count, true);

  IdArray ret_col = IndexSelect(csr.indices, idx);
  IdArray ret_data = CSRHasData(csr) ? IndexSelect(csr.data, idx) : idx;

  IdArray col_hash = NewIdArray(csr.num_cols, ctx, nbits);
  Scatter_(cols, Range(0, cols->shape[0], nbits, ctx), col_hash);
  ret_col = IndexSelect(col_hash, ret_col);

  return CSRMatrix(new_nrows, new_ncols, ret_indptr, ret_col, ret_data);
}

template CSRMatrix CSRSliceMatrix<kDGLSYCL, int32_t>(
    CSRMatrix csr, runtime::NDArray rows, runtime::NDArray cols);
template CSRMatrix CSRSliceMatrix<kDGLSYCL, int64_t>(
    CSRMatrix csr, runtime::NDArray rows, runtime::NDArray cols);

}  // namespace sycl
}  // namespace aten
}  // namespace dgl