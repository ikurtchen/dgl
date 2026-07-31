/**
 *  Copyright (c) 2017-2022 by Contributors
 * @file sycl_device_api.cc
 * @brief SYCL specific API
 */
#include <sycl/sycl.hpp>
#include <dgl/runtime/device_api.h>
#include <dgl/runtime/registry.h>
#include <dmlc/thread_local.h>

#include "sycl_common.h"

namespace dgl {
namespace runtime {

struct SYCLThreadLocalEntry {
  std::unique_ptr<sycl::queue> queue;
};

class SYCLDeviceAPI final : public DeviceAPI {
 public:
  SYCLDeviceAPI() {
    try {
      auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
      is_available_ = !devices.empty();
    } catch (...) {
      is_available_ = false;
    }
  }

  bool IsAvailable() final { return is_available_; }

  void SetDevice(DGLContext ctx) final {
    try {
      auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
      CHECK_LT(static_cast<size_t>(ctx.device_id), devices.size())
          << "SYCL device id " << ctx.device_id << " out of range";
      dmlc::ThreadLocalStore<SYCLThreadLocalEntry>::Get()->queue.reset(
          new sycl::queue(devices[ctx.device_id],
                          sycl::property::queue::in_order()));
    } catch (const sycl::exception& e) {
      LOG(FATAL) << "SYCL exception in SetDevice: " << e.what();
    }
  }

  void GetAttr(DGLContext ctx, DeviceAttrKind kind, DGLRetValue* rv) final {
    int value = 0;
    switch (kind) {
      case kExist:
        value = 1;
        break;
      case kMaxThreadsPerBlock: {
        try {
          auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
          if (ctx.device_id < static_cast<int>(devices.size())) {
            value = static_cast<int>(
                devices[ctx.device_id]
                    .template get_info<sycl::info::device::max_work_group_size>());
          }
        } catch (...) {}
        break;
      }
      case kWarpSize: {
        try {
          auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
          if (ctx.device_id < static_cast<int>(devices.size())) {
            value = static_cast<int>(
                devices[ctx.device_id]
                    .template get_info<
                        sycl::info::device::sub_group_sizes>()
                    .back());
          }
        } catch (...) {}
        break;
      }
      case kMaxSharedMemoryPerBlock: {
        try {
          auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
          if (ctx.device_id < static_cast<int>(devices.size())) {
            value = static_cast<int>(
                devices[ctx.device_id]
                    .template get_info<sycl::info::device::local_mem_size>());
          }
        } catch (...) {}
        break;
      }
      case kDeviceName: {
        try {
          auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
          if (ctx.device_id < static_cast<int>(devices.size())) {
            *rv = devices[ctx.device_id]
                      .template get_info<sycl::info::device::name>();
          } else {
            *rv = std::string("Unknown SYCL GPU");
          }
        } catch (...) {
          *rv = std::string("Unknown SYCL GPU");
        }
        return;
      }
      default:
        value = 0;
        break;
    }
    *rv = value;
  }

  void* AllocDataSpace(
      DGLContext ctx, size_t nbytes, size_t alignment,
      DGLDataType type_hint) final {
    SetDevice(ctx);
    auto& queue = getCurrentSYCLQueue();
    void* ret = sycl::malloc_device(nbytes, queue);
    return ret;
  }

  void FreeDataSpace(DGLContext ctx, void* ptr) final {
    SetDevice(ctx);
    auto& queue = getCurrentSYCLQueue();
    sycl::free(ptr, queue);
  }

  void CopyDataFromTo(
      const void* from, size_t from_offset, void* to, size_t to_offset,
      size_t size, DGLContext ctx_from, DGLContext ctx_to,
      DGLDataType type_hint, DGLStreamHandle stream) {
    auto sycl_queue = static_cast<sycl::queue*>(stream);
    from = static_cast<const char*>(from) + from_offset;
    to = static_cast<char*>(to) + to_offset;
    if (ctx_from.device_type == kDGLSYCL && ctx_to.device_type == kDGLSYCL) {
      SYCL_CALL(sycl_queue->memcpy(to, from, size));
    } else if (
        ctx_from.device_type == kDGLSYCL && ctx_to.device_type == kDGLCPU) {
      SYCL_CALL(sycl_queue->memcpy(to, from, size));
    } else if (
        ctx_from.device_type == kDGLCPU && ctx_to.device_type == kDGLSYCL) {
      SYCL_CALL(sycl_queue->memcpy(to, from, size));
    } else {
      LOG(FATAL) << "expect copy from/to SYCL or between SYCL";
    }
  }

  void CopyDataFromTo(
      const void* from, size_t from_offset, void* to, size_t to_offset,
      size_t size, DGLContext ctx_from, DGLContext ctx_to,
      DGLDataType type_hint) final {
    auto stream = GetStream();
    CopyDataFromTo(
        from, from_offset, to, to_offset, size, ctx_from, ctx_to, type_hint,
        stream);
  }

  void RecordedCopyDataFromTo(
      void* from, size_t from_offset, void* to, size_t to_offset, size_t size,
      DGLContext ctx_from, DGLContext ctx_to, DGLDataType type_hint,
      void* pytorch_ctx) final {
    auto stream = GetStream();
    CopyDataFromTo(
        from, from_offset, to, to_offset, size, ctx_from, ctx_to, type_hint,
        stream);
  }

  DGLStreamHandle CreateStream(DGLContext ctx) {
    SetDevice(ctx);
    sycl::queue* q = new sycl::queue(
        getCurrentSYCLQueue().get_device(),
        sycl::property::queue::in_order());
    return static_cast<DGLStreamHandle>(q);
  }

  void FreeStream(DGLContext ctx, DGLStreamHandle stream) {
    auto q = static_cast<sycl::queue*>(stream);
    delete q;
  }

  void SyncStreamFromTo(
      DGLContext ctx, DGLStreamHandle event_src, DGLStreamHandle event_dst) {
    auto src_queue = static_cast<sycl::queue*>(event_src);
    auto dst_queue = static_cast<sycl::queue*>(event_dst);
    src_queue->wait();
    dst_queue->wait();
  }

  void StreamSync(DGLContext ctx, DGLStreamHandle stream) final {
    auto sycl_queue = static_cast<sycl::queue*>(stream);
    SYCL_CALL(sycl_queue->wait());
  }

  void SetStream(DGLContext ctx, DGLStreamHandle stream) final {}

  DGLStreamHandle GetStream() const final {
    return static_cast<DGLStreamHandle>(&getCurrentSYCLQueue());
  }

  void* AllocWorkspace(
      DGLContext ctx, size_t size, DGLDataType type_hint) final {
    SetDevice(ctx);
    return SYCLThreadEntry::ThreadLocal()->pool.AllocWorkspace(ctx, size);
  }

  void FreeWorkspace(DGLContext ctx, void* data) final {
    SetDevice(ctx);
    SYCLThreadEntry::ThreadLocal()->pool.FreeWorkspace(ctx, data);
  }

  static const std::shared_ptr<SYCLDeviceAPI>& Global() {
    static std::shared_ptr<SYCLDeviceAPI> inst =
        std::make_shared<SYCLDeviceAPI>();
    return inst;
  }

 private:
  bool is_available_ = true;
};

typedef dmlc::ThreadLocalStore<SYCLThreadEntry> SYCLThreadStore;

SYCLThreadEntry::SYCLThreadEntry() : pool(kDGLSYCL, SYCLDeviceAPI::Global()) {}

SYCLThreadEntry* SYCLThreadEntry::ThreadLocal() {
  return SYCLThreadStore::Get();
}

sycl::queue& getCurrentSYCLQueue() {
  return *dmlc::ThreadLocalStore<SYCLThreadLocalEntry>::Get()->queue;
}

DGL_REGISTER_GLOBAL("device_api.sycl")
    .set_body([](DGLArgs args, DGLRetValue* rv) {
      DeviceAPI* ptr = SYCLDeviceAPI::Global().get();
      *rv = static_cast<void*>(ptr);
    });

}  // namespace runtime
}  // namespace dgl