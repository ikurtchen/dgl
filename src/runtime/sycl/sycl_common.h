/**
 *  Copyright (c) 2017 by Contributors
 * @file sycl_common.h
 * @brief Common utilities for SYCL
 */
#ifndef DGL_RUNTIME_SYCL_SYCL_COMMON_H_
#define DGL_RUNTIME_SYCL_SYCL_COMMON_H_

#include <sycl/sycl.hpp>
#include <dgl/runtime/packed_func.h>

#include <memory>
#include <string>

#include "../workspace_pool.h"

namespace dgl {
namespace runtime {

class SYCLWorkspaceAllocator {
  DGLContext ctx;

 public:
  typedef char value_type;

  void operator()(void* ptr) const {
    runtime::DeviceAPI::Get(ctx)->FreeWorkspace(ctx, ptr);
  }

  explicit SYCLWorkspaceAllocator(DGLContext ctx) : ctx(ctx) {}

  SYCLWorkspaceAllocator& operator=(const SYCLWorkspaceAllocator&) = default;

  template <typename T>
  std::unique_ptr<T, SYCLWorkspaceAllocator> alloc_unique(
      std::size_t size) const {
    return std::unique_ptr<T, SYCLWorkspaceAllocator>(
        reinterpret_cast<T*>(runtime::DeviceAPI::Get(ctx)->AllocWorkspace(
            ctx, sizeof(T) * size)),
        *this);
  }

  char* allocate(std::ptrdiff_t size) const {
    return reinterpret_cast<char*>(
        runtime::DeviceAPI::Get(ctx)->AllocWorkspace(ctx, size));
  }

  void deallocate(char* ptr, std::size_t) const {
    runtime::DeviceAPI::Get(ctx)->FreeWorkspace(ctx, ptr);
  }
};

template <typename T>
inline bool is_zero(T size) {
  return size == 0;
}

#define SYCL_CALL(func)                                                         \
  {                                                                             \
    try {                                                                       \
      (func);                                                                   \
    } catch (const sycl::exception& e) {                                        \
      LOG(FATAL) << "SYCL exception: " << e.what()                              \
                 << " (" << __FILE__ << ":" << __LINE__ << ")";                 \
    } catch (const std::exception& e) {                                         \
      LOG(FATAL) << "Standard exception in SYCL call: " << e.what()             \
                 << " (" << __FILE__ << ":" << __LINE__ << ")";                 \
    }                                                                           \
  }

sycl::queue& getCurrentSYCLQueue();

/** @brief Thread local workspace */
class SYCLThreadEntry {
 public:
  /** @brief thread local pool*/
  WorkspacePool pool;
  /** @brief constructor */
  SYCLThreadEntry();
  // get the threadlocal workspace
  static SYCLThreadEntry* ThreadLocal();
};

}  // namespace runtime
}  // namespace dgl
#endif  // DGL_RUNTIME_SYCL_SYCL_COMMON_H_