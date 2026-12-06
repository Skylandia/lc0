/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.
*/

#if defined(USE_HIP) && defined(USE_HIPBLASLT)

#include "neural/backends/cuda/hipblaslt_gemm.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace lczero {
namespace hip_backend {
namespace {

constexpr size_t kWorkspaceBytes = 32 * 1024 * 1024;
constexpr size_t kMaxTuneBytes = 256 * 1024 * 1024;
constexpr int kMaxHeuristicAlgos = 8;
constexpr uint64_t kMinAutotuneElems = 32768;

class ScopedRelaxedCapture {
 public:
  ScopedRelaxedCapture() {
    mode_ = hipStreamCaptureModeRelaxed;
    active_ = (hipThreadExchangeStreamCaptureMode(&mode_) == hipSuccess);
  }
  ~ScopedRelaxedCapture() {
    if (active_) {
      (void)hipThreadExchangeStreamCaptureMode(&mode_);
    }
  }

 private:
  hipStreamCaptureMode mode_ = hipStreamCaptureModeGlobal;
  bool active_ = false;
};

inline size_t Align256(size_t v) {
  return (v + 255u) & ~static_cast<size_t>(255u);
}

inline int64_t CompactStride(int64_t orig_stride, int64_t ld, uint64_t cols) {
  if (orig_stride == 0) return 0;
  const int64_t min_elems = ld * static_cast<int64_t>(cols);
  return (min_elems + 255) & ~static_cast<int64_t>(255);
}

size_t ElementSize(hipDataType dt) {
  switch (dt) {
    case HIP_R_16F:
    case HIP_R_16BF:
      return 2;
    case HIP_R_32F:
      return 4;
    default:
      return 0;
  }
}

bool HasBiasEpilogue(hipblasLtEpilogue_t epilogue) {
  return epilogue == HIPBLASLT_EPILOGUE_BIAS ||
         epilogue == HIPBLASLT_EPILOGUE_RELU_BIAS ||
         epilogue == HIPBLASLT_EPILOGUE_GELU_BIAS;
}

bool AutotuneEnabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("LC0_HIPBLASLT_AUTOTUNE");
    return !(env != nullptr && env[0] == '0' && env[1] == '\0');
  }();
  return enabled;
}

bool ShouldAutotune(int m, int n, int k, int batchCount) {
  if (!AutotuneEnabled() || m <= 4 || n <= 2) return false;
  const uint64_t elems = static_cast<uint64_t>(m) *
                          static_cast<uint64_t>(n) *
                          static_cast<uint64_t>(k) *
                          static_cast<uint64_t>(std::max(1, batchCount));
  return elems >= kMinAutotuneElems;
}

struct GemmKey {
  int device;
  int transa;
  int transb;
  int m;
  int n;
  int k;
  int aType;
  int lda;
  long long int strideA;
  int bType;
  int ldb;
  long long int strideB;
  int cType;
  int ldc;
  long long int strideC;
  int batchCount;
  int epilogue;
  int biasType;

  bool operator==(const GemmKey& o) const {
    return device == o.device && transa == o.transa && transb == o.transb &&
           m == o.m && n == o.n && k == o.k && aType == o.aType &&
           lda == o.lda && strideA == o.strideA && bType == o.bType &&
           ldb == o.ldb && strideB == o.strideB && cType == o.cType &&
           ldc == o.ldc && strideC == o.strideC && batchCount == o.batchCount &&
           epilogue == o.epilogue && biasType == o.biasType;
  }
};

struct GemmKeyHash {
  size_t operator()(const GemmKey& key) const {
    size_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
      h ^= static_cast<size_t>(v);
      h *= 1099511628211ULL;
    };
    mix(key.device);
    mix((static_cast<uint64_t>(key.transa) << 8) | key.transb);
    mix((static_cast<uint64_t>(key.m) << 32) | static_cast<uint32_t>(key.n));
    mix((static_cast<uint64_t>(key.k) << 32) |
        static_cast<uint32_t>(key.batchCount));
    mix((static_cast<uint64_t>(key.aType) << 16) |
        (static_cast<uint64_t>(key.bType) << 8) | key.cType);
    mix((static_cast<uint64_t>(key.lda) << 32) | static_cast<uint32_t>(key.ldb));
    mix((static_cast<uint64_t>(key.ldc) << 32) |
        static_cast<uint32_t>(key.epilogue));
    mix(key.strideA);
    mix(key.strideB);
    mix(key.strideC);
    mix(key.biasType);
    return h;
  }
};

struct MatrixDims {
  uint64_t rowsA, colsA;
  uint64_t rowsB, colsB;
};

inline MatrixDims ComputeDims(const GemmKey& key) {
  const auto transa = static_cast<hipblasOperation_t>(key.transa);
  const auto transb = static_cast<hipblasOperation_t>(key.transb);
  return {
      (transa == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.m)
                               : static_cast<uint64_t>(key.k),
      (transa == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.k)
                               : static_cast<uint64_t>(key.m),
      (transb == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.k)
                               : static_cast<uint64_t>(key.n),
      (transb == HIPBLAS_OP_N) ? static_cast<uint64_t>(key.n)
                               : static_cast<uint64_t>(key.k),
  };
}

struct CachedPlan {
  bool valid = false;
  hipblasLtMatmulAlgo_t algo{};
  size_t workspace_size = 0;
  mutable std::mutex bias_mutex;
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t layA = nullptr;
  hipblasLtMatrixLayout_t layB = nullptr;
  hipblasLtMatrixLayout_t layC = nullptr;
};

hipblasStatus_t CreateMatrixLayout(hipblasLtMatrixLayout_t* layout,
                                   hipDataType dtype, uint64_t rows,
                                   uint64_t cols, int64_t ld, int batchCount,
                                   int64_t stride) {
  hipblasStatus_t st = hipblasLtMatrixLayoutCreate(layout, dtype, rows, cols, ld);
  if (st != HIPBLAS_STATUS_SUCCESS || batchCount <= 1) return st;

  st = hipblasLtMatrixLayoutSetAttribute(
      *layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount,
      sizeof(batchCount));
  if (st != HIPBLAS_STATUS_SUCCESS) return st;
  return hipblasLtMatrixLayoutSetAttribute(
      *layout, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
      sizeof(stride));
}

hipblasStatus_t CreateMatmulDesc(hipblasLtMatmulDesc_t* desc,
                                 hipblasOperation_t transa,
                                 hipblasOperation_t transb,
                                 hipblasLtEpilogue_t epilogue,
                                 const void* bias, hipDataType biasType) {
  hipblasStatus_t st =
      hipblasLtMatmulDescCreate(desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;

  auto set_attr = [&](hipblasLtMatmulDescAttributes_t attr, const void* val,
                      size_t sz) {
    if (st == HIPBLAS_STATUS_SUCCESS) {
      st = hipblasLtMatmulDescSetAttribute(*desc, attr, val, sz);
    }
  };

  set_attr(HIPBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
  set_attr(HIPBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
  if (epilogue != HIPBLASLT_EPILOGUE_DEFAULT) {
    set_attr(HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
  }
  if (bias != nullptr) {
    set_attr(HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    set_attr(HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType));
  }
  return st;
}

struct DeviceState {
  int device = 0;
  hipblasLtHandle_t lt_handle = nullptr;
  hipStream_t tune_stream = nullptr;
  hipEvent_t ev_start = nullptr;
  hipEvent_t ev_stop = nullptr;
  void* tune_ws = nullptr;

  void* tune_buf = nullptr;
  size_t tune_buf_bytes = 0;
  std::mutex tune_mutex;

  std::mutex ws_mutex;
  std::unordered_map<hipStream_t, void*> stream_workspaces;

  bool Init(int dev) {
    ScopedRelaxedCapture relaxed;
    device = dev;
    return hipSetDevice(dev) == hipSuccess &&
           hipblasLtCreate(&lt_handle) == HIPBLAS_STATUS_SUCCESS &&
           hipStreamCreateWithFlags(&tune_stream, hipStreamNonBlocking) ==
               hipSuccess &&
           hipEventCreate(&ev_start) == hipSuccess &&
           hipEventCreate(&ev_stop) == hipSuccess &&
           hipMalloc(&tune_ws, kWorkspaceBytes) == hipSuccess;
  }

  void* GetWorkspace(hipStream_t stream) {
    {
      std::lock_guard<std::mutex> lock(ws_mutex);
      auto it = stream_workspaces.find(stream);
      if (it != stream_workspaces.end()) return it->second;
    }
    ScopedRelaxedCapture relaxed;
    void* ws = nullptr;
    if (hipMalloc(&ws, kWorkspaceBytes) != hipSuccess) return nullptr;
    std::lock_guard<std::mutex> lock(ws_mutex);
    auto [it, inserted] = stream_workspaces.emplace(stream, ws);
    if (!inserted) {
      (void)hipFree(ws);
      return it->second;
    }
    return ws;
  }

  bool EnsureTuneBuffer(size_t bytes) {
    if (bytes <= tune_buf_bytes) return true;
    if (tune_buf != nullptr) {
      (void)hipFree(tune_buf);
      tune_buf = nullptr;
      tune_buf_bytes = 0;
    }
    if (hipMalloc(&tune_buf, bytes) != hipSuccess) return false;
    if (hipMemsetAsync(tune_buf, 0, bytes, tune_stream) != hipSuccess) {
      return false;
    }
    tune_buf_bytes = bytes;
    return true;
  }
};

class HipblasLtManager {
 public:
  static HipblasLtManager& Instance() {
    static HipblasLtManager* instance = new HipblasLtManager();
    return *instance;
  }

  DeviceState* GetDeviceState(int device) {
    {
      std::shared_lock<std::shared_mutex> lock(dev_mutex_);
      auto it = devices_.find(device);
      if (it != devices_.end()) return it->second.get();
    }
    std::unique_lock<std::shared_mutex> lock(dev_mutex_);
    auto it = devices_.find(device);
    if (it != devices_.end()) return it->second.get();
    auto state = std::make_unique<DeviceState>();
    if (!state->Init(device)) return nullptr;
    DeviceState* ptr = state.get();
    devices_.emplace(device, std::move(state));
    return ptr;
  }

  const CachedPlan* GetOrBuildPlan(DeviceState* dev, const GemmKey& key) {
    {
      std::shared_lock<std::shared_mutex> lock(cache_mutex_);
      auto it = plan_cache_.find(key);
      if (it != plan_cache_.end()) return it->second.get();
    }

    auto ptr = BuildPlan(dev, key);

    std::unique_lock<std::shared_mutex> lock(cache_mutex_);
    auto [it, inserted] = plan_cache_.emplace(key, std::move(ptr));
    if (!inserted && it->second != nullptr) {
      return it->second.get();
    }
    return it->second.get();
  }

 private:
  std::unique_ptr<CachedPlan> BuildPlan(DeviceState* dev, const GemmKey& key) {
    ScopedRelaxedCapture relaxed;
    auto plan = std::make_unique<CachedPlan>();

    const auto dims = ComputeDims(key);
    const auto transa = static_cast<hipblasOperation_t>(key.transa);
    const auto transb = static_cast<hipblasOperation_t>(key.transb);
    const auto epilogue = static_cast<hipblasLtEpilogue_t>(key.epilogue);
    const auto biasType = static_cast<hipDataType>(key.biasType);

    if (CreateMatrixLayout(&plan->layA, static_cast<hipDataType>(key.aType),
                           dims.rowsA, dims.colsA, key.lda, key.batchCount,
                           key.strideA) != HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(&plan->layB, static_cast<hipDataType>(key.bType),
                           dims.rowsB, dims.colsB, key.ldb, key.batchCount,
                           key.strideB) != HIPBLAS_STATUS_SUCCESS ||
        CreateMatrixLayout(&plan->layC, static_cast<hipDataType>(key.cType),
                           key.m, key.n, key.ldc, key.batchCount,
                           key.strideC) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(*plan);
      return plan;
    }

    const bool has_bias = HasBiasEpilogue(epilogue);
    const void* placeholder_bias = has_bias ? dev->tune_ws : nullptr;
    if (CreateMatmulDesc(&plan->desc, transa, transb, epilogue, placeholder_bias,
                         biasType) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(*plan);
      return plan;
    }

    hipblasLtMatmulPreference_t pref = nullptr;
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
      DestroyPlan(*plan);
      return plan;
    }
    const size_t max_ws = kWorkspaceBytes;
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
        sizeof(max_ws));

    hipblasLtMatmulHeuristicResult_t results[kMaxHeuristicAlgos];
    int returned = 0;
    hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(
        dev->lt_handle, plan->desc, plan->layA, plan->layB, plan->layC, plan->layC,
        pref, kMaxHeuristicAlgos, results, &returned);
    (void)hipblasLtMatmulPreferenceDestroy(pref);

    if (st != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
      DestroyPlan(*plan);
      return plan;
    }

    int best_idx = 0;
    if (returned > 1 && ShouldAutotune(key.m, key.n, key.k, key.batchCount)) {
      best_idx = Autotune(dev, key, dims, *plan, results, returned, has_bias);
    }

    plan->algo = results[best_idx].algo;
    plan->workspace_size = results[best_idx].workspaceSize;
    plan->valid = true;
    return plan;
  }

  int Autotune(DeviceState* dev, const GemmKey& key, const MatrixDims& dims,
               const CachedPlan& plan,
               const hipblasLtMatmulHeuristicResult_t* results, int count,
               bool has_bias) {
    if (hipSetDevice(dev->device) != hipSuccess) return 0;
    std::lock_guard<std::mutex> lock(dev->tune_mutex);

    const auto aType = static_cast<hipDataType>(key.aType);
    const auto bType = static_cast<hipDataType>(key.bType);
    const auto cType = static_cast<hipDataType>(key.cType);
    const auto biasType = static_cast<hipDataType>(key.biasType);

    const size_t elemA = ElementSize(aType);
    const size_t elemB = ElementSize(bType);
    const size_t elemC = ElementSize(cType);
    const size_t elemBias = ElementSize(biasType);
    if (elemA == 0 || elemB == 0 || elemC == 0) return 0;

    const int64_t sA =
        key.batchCount > 1 ? CompactStride(key.strideA, key.lda, dims.colsA) : 0;
    const int64_t sB =
        key.batchCount > 1 ? CompactStride(key.strideB, key.ldb, dims.colsB) : 0;
    const int64_t sC =
        key.batchCount > 1 ? CompactStride(key.strideC, key.ldc, key.n) : 0;

    const size_t elemsA =
        (sA > 0 ? static_cast<size_t>(sA) * key.batchCount
                : static_cast<size_t>(key.lda) * dims.colsA);
    const size_t elemsB =
        (sB > 0 ? static_cast<size_t>(sB) * key.batchCount
                : static_cast<size_t>(key.ldb) * dims.colsB);
    const size_t elemsC =
        (sC > 0 ? static_cast<size_t>(sC) * key.batchCount
                : static_cast<size_t>(key.ldc) * key.n);

    const size_t bytesA = Align256(elemsA * elemA);
    const size_t bytesB = Align256(elemsB * elemB);
    const size_t bytesC = Align256(elemsC * elemC);
    const size_t bytesBias = has_bias ? Align256(key.m * elemBias) : 0;
    const size_t totalBytes = bytesA + bytesB + bytesC + bytesBias;

    if (totalBytes > kMaxTuneBytes || !dev->EnsureTuneBuffer(totalBytes)) {
      return 0;
    }

    auto* base = static_cast<uint8_t*>(dev->tune_buf);
    void* ptrA = base;
    void* ptrB = base + bytesA;
    void* ptrC = base + bytesA + bytesB;
    void* ptrBias = has_bias ? (base + bytesA + bytesB + bytesC) : nullptr;

    hipblasLtMatrixLayout_t layA = plan.layA;
    hipblasLtMatrixLayout_t layB = plan.layB;
    hipblasLtMatrixLayout_t layC = plan.layC;
    const bool custom_layouts =
        (key.batchCount > 1 &&
         (sA != key.strideA || sB != key.strideB || sC != key.strideC));
    if (custom_layouts) {
      layA = layB = layC = nullptr;
      if (CreateMatrixLayout(&layA, aType, dims.rowsA, dims.colsA, key.lda,
                             key.batchCount, sA) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(&layB, bType, dims.rowsB, dims.colsB, key.ldb,
                             key.batchCount, sB) != HIPBLAS_STATUS_SUCCESS ||
          CreateMatrixLayout(&layC, cType, key.m, key.n, key.ldc,
                             key.batchCount, sC) != HIPBLAS_STATUS_SUCCESS) {
        if (layA) (void)hipblasLtMatrixLayoutDestroy(layA);
        if (layB) (void)hipblasLtMatrixLayoutDestroy(layB);
        if (layC) (void)hipblasLtMatrixLayoutDestroy(layC);
        return 0;
      }
    }

    hipblasLtMatmulDesc_t desc = plan.desc;
    if (has_bias) {
      desc = nullptr;
      if (CreateMatmulDesc(&desc, static_cast<hipblasOperation_t>(key.transa),
                           static_cast<hipblasOperation_t>(key.transb),
                           static_cast<hipblasLtEpilogue_t>(key.epilogue),
                           ptrBias, biasType) != HIPBLAS_STATUS_SUCCESS) {
        if (custom_layouts) {
          (void)hipblasLtMatrixLayoutDestroy(layA);
          (void)hipblasLtMatrixLayoutDestroy(layB);
          (void)hipblasLtMatrixLayoutDestroy(layC);
        }
        return 0;
      }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    float best_ms = std::numeric_limits<float>::max();
    int best_idx = 0;

    for (int i = 0; i < count; ++i) {
      if (results[i].state != HIPBLAS_STATUS_SUCCESS ||
          results[i].workspaceSize > kWorkspaceBytes) {
        continue;
      }

      if (hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB, layB,
                          &beta, ptrC, layC, ptrC, layC, &results[i].algo,
                          dev->tune_ws, kWorkspaceBytes,
                          dev->tune_stream) != HIPBLAS_STATUS_SUCCESS) {
        continue;
      }

      if (hipEventRecord(dev->ev_start, dev->tune_stream) != hipSuccess) break;
      bool ok = true;
      for (int it = 0; it < 2; ++it) {
        if (hipblasLtMatmul(dev->lt_handle, desc, &alpha, ptrA, layA, ptrB,
                            layB, &beta, ptrC, layC, ptrC, layC,
                            &results[i].algo, dev->tune_ws, kWorkspaceBytes,
                            dev->tune_stream) != HIPBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (hipEventRecord(dev->ev_stop, dev->tune_stream) != hipSuccess ||
          hipEventSynchronize(dev->ev_stop) != hipSuccess) {
        break;
      }

      float ms = 0.0f;
      if (hipEventElapsedTime(&ms, dev->ev_start, dev->ev_stop) == hipSuccess &&
          ms > 0.0f && ms < best_ms) {
        best_ms = ms;
        best_idx = i;
      }
    }

    if (has_bias && desc != nullptr) {
      (void)hipblasLtMatmulDescDestroy(desc);
    }
    if (custom_layouts) {
      (void)hipblasLtMatrixLayoutDestroy(layA);
      (void)hipblasLtMatrixLayoutDestroy(layB);
      (void)hipblasLtMatrixLayoutDestroy(layC);
    }
    return best_idx;
  }

  static void DestroyPlan(CachedPlan& plan) {
    if (plan.desc) {
      (void)hipblasLtMatmulDescDestroy(plan.desc);
      plan.desc = nullptr;
    }
    if (plan.layA) {
      (void)hipblasLtMatrixLayoutDestroy(plan.layA);
      plan.layA = nullptr;
    }
    if (plan.layB) {
      (void)hipblasLtMatrixLayoutDestroy(plan.layB);
      plan.layB = nullptr;
    }
    if (plan.layC) {
      (void)hipblasLtMatrixLayoutDestroy(plan.layC);
      plan.layC = nullptr;
    }
    plan.algo = {};
    plan.workspace_size = 0;
    plan.valid = false;
  }

  std::shared_mutex dev_mutex_;
  std::unordered_map<int, std::unique_ptr<DeviceState>> devices_;

  std::shared_mutex cache_mutex_;
  std::unordered_map<GemmKey, std::unique_ptr<CachedPlan>, GemmKeyHash>
      plan_cache_;
};

}  // namespace

hipblasStatus_t HipblasLtGemm(
    hipblasHandle_t handle, hipblasOperation_t transa,
    hipblasOperation_t transb, int m, int n, int k, float alpha, const void* A,
    hipDataType aType, int lda, long long int strideA, const void* B,
    hipDataType bType, int ldb, long long int strideB, float beta, void* C,
    hipDataType cType, int ldc, long long int strideC, int batchCount,
    const void* bias, hipDataType biasType, hipblasLtEpilogue_t epilogue) {
  if (m <= 0 || n <= 0 || k <= 0 || batchCount <= 0 ||
      ElementSize(aType) == 0 || ElementSize(bType) == 0 ||
      ElementSize(cType) == 0) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }

  hipStream_t stream = nullptr;
  hipblasStatus_t st = hipblasGetStream(handle, &stream);
  if (st != HIPBLAS_STATUS_SUCCESS) return st;

  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) return HIPBLAS_STATUS_INTERNAL_ERROR;

  auto& mgr = HipblasLtManager::Instance();
  DeviceState* dev = mgr.GetDeviceState(device);
  if (dev == nullptr) return HIPBLAS_STATUS_NOT_INITIALIZED;

  const GemmKey key{
      device,  static_cast<int>(transa), static_cast<int>(transb),
      m,       n,                        k,
      static_cast<int>(aType),           lda,
      batchCount > 1 ? strideA : 0,      static_cast<int>(bType),
      ldb,     batchCount > 1 ? strideB : 0,
      static_cast<int>(cType),           ldc,
      batchCount > 1 ? strideC : 0,      batchCount,
      static_cast<int>(epilogue),        static_cast<int>(biasType),
  };

  const CachedPlan* plan = mgr.GetOrBuildPlan(dev, key);
  if (plan == nullptr || !plan->valid) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
  }

  void* ws = nullptr;
  size_t ws_size = 0;
  if (plan->workspace_size > 0) {
    ws = dev->GetWorkspace(stream);
    if (ws == nullptr) return HIPBLAS_STATUS_ALLOC_FAILED;
    ws_size = kWorkspaceBytes;
  }

  if (bias != nullptr && HasBiasEpilogue(epilogue)) {
    std::lock_guard<std::mutex> lock(plan->bias_mutex);
    if (hipblasLtMatmulDescSetAttribute(
            plan->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias,
            sizeof(bias)) == HIPBLAS_STATUS_SUCCESS) {
      st = hipblasLtMatmul(dev->lt_handle, plan->desc, &alpha, A, plan->layA, B,
                           plan->layB, &beta, C, plan->layC, C, plan->layC,
                           &plan->algo, ws, ws_size, stream);
      const void* null_bias = nullptr;
      (void)hipblasLtMatmulDescSetAttribute(
          plan->desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &null_bias,
          sizeof(null_bias));
      return st;
    }
  }

  return hipblasLtMatmul(dev->lt_handle, plan->desc, &alpha, A, plan->layA, B,
                         plan->layB, &beta, C, plan->layC, C, plan->layC,
                         &plan->algo, ws, ws_size, stream);
}

}  // namespace hip_backend
}  // namespace lczero

#endif  // defined(USE_HIP) && defined(USE_HIPBLASLT)
