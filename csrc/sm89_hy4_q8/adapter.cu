#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

namespace {
struct Spec {
    const unsigned char *image;
    const char *name;
    int shared;
    int threads;
    int bh;
};
#include <specs.inc>
constexpr size_t kernel_count = sizeof(specs) / sizeof(*specs);
static_assert(kernel_count == 21); // 3 head sizes * (4 attn splits + 3 merge splits)

int kernel_base(int heads) {
    switch (heads) {
        case 16: return 0;
        case 32: return 7;
        case 64: return 14;
        default: return -1;
    }
}

bool driver_ok(CUresult rc, const char *operation) {
    if (rc == CUDA_SUCCESS) return true;
    const char *error = nullptr;
    cuGetErrorString(rc, &error);
    std::fprintf(stderr, "Hy4 FlashMLA %s: %s\n", operation, error ? error : "CUDA driver error");
    return false;
}
bool runtime_ok(cudaError_t rc, const char *operation) {
    if (rc == cudaSuccess) return true;
    std::fprintf(stderr, "Hy4 FlashMLA %s: %s\n", operation, cudaGetErrorString(rc));
    return false;
}

struct Modules {
    CUcontext ctx = nullptr;
    CUfunction functions[kernel_count]{};
    CUmodule handles[kernel_count]{};
    bool ready = false;
    ~Modules() {
        CUcontext old;
        if (!ctx || cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
        cuCtxSynchronize();
        for (CUmodule module : handles)
            if (module) cuModuleUnload(module);
        cuCtxPopCurrent(&old);
    }
    bool load(CUcontext owner) {
        ctx = owner;
        CUdevice dev;
        int major, minor;
        if (!driver_ok(cuCtxGetDevice(&dev), "device") ||
            !driver_ok(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev), "SM major") ||
            !driver_ok(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev), "SM minor") ||
            major != 8 || minor != 9) return false;
        for (size_t i = 0; i < kernel_count; ++i) {
            if (!driver_ok(cuModuleLoadData(&handles[i], specs[i].image), "load cubin") ||
                !driver_ok(cuModuleGetFunction(&functions[i], handles[i], specs[i].name), "find kernel")) return false;
            if (specs[i].shared >= 48 * 1024 &&
                !driver_ok(cuFuncSetAttribute(functions[i], CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                              specs[i].shared), "dynamic shared memory")) return false;
        }
        std::fprintf(stderr, "Hy4 FlashMLA SM89 Q8 modules loaded on CUDA%d (_quantized_mla_kernel, _mla_kernel, _merge)\n", dev);
        return ready = true;
    }
    bool launch(int i, int x, int y, int z, cudaStream_t stream, void **args) const {
        return driver_ok(cuLaunchKernel(functions[i], x, y, z, specs[i].threads, 1, 1,
                                        specs[i].shared, stream, args, nullptr), specs[i].name);
    }
};

struct Workspace {
    CUcontext ctx = nullptr;
    std::mutex mutex;
    char *data = nullptr;
    size_t bytes = 0;
    ~Workspace() {
        CUcontext old;
        if (!data || !ctx || cuCtxPushCurrent(ctx) != CUDA_SUCCESS) return;
        cuCtxSynchronize();
        cuMemFree(reinterpret_cast<CUdeviceptr>(data));
        cuCtxPopCurrent(&old);
    }
    bool reserve(size_t needed) {
        if (bytes >= needed) return true;
        const size_t size = std::max(needed, size_t(16) << 20);
        char *fresh = nullptr;
        if (!runtime_ok(cudaMalloc(&fresh, size), "allocate stream workspace")) return false;
        if (data && !runtime_ok(cudaFree(data), "release old workspace")) {
            cudaFree(fresh);
            return false;
        }
        data = fresh;
        bytes = size;
        return true;
    }
};

struct Binding {
    CUcontext ctx{};
    cudaStream_t stream{};
    Modules *modules{};
    Workspace *ws{};
};

Binding get_binding(cudaStream_t stream) {
    CUcontext ctx = nullptr;
    if (!driver_ok(cuCtxGetCurrent(&ctx), "current context") || !ctx) return {};
    thread_local std::array<Binding, 4> recent{};
    for (const Binding &entry : recent)
        if (entry.ctx == ctx && entry.stream == stream) return entry;
    static std::mutex lock;
    static std::map<CUcontext, Modules> contexts;
    static std::map<std::pair<CUcontext, cudaStream_t>, Workspace> streams;
    std::lock_guard<std::mutex> guard(lock);
    auto result = contexts.try_emplace(ctx);
    Modules &modules = result.first->second;
    if (result.second) modules.load(ctx);
    if (!modules.ready) return {};
    Workspace &ws = streams[{ctx, stream}];
    ws.ctx = ctx;
    Binding b{ctx, stream, &modules, &ws};
    std::rotate(recent.rbegin(), recent.rbegin() + 1, recent.rend());
    recent[0] = b;
    return b;
}

size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }

__global__ void prepare(const float *q, __half *qhalf, const int *keys, int ldk,
                        const int *lo, const int *nk, int *indices, int *lengths,
                        float *no_sink, int heads, int cap, int first, int window, int ring) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int vectors = heads * 576 / 4;
    if (i < vectors) {
        const size_t off = size_t(t) * vectors + i;
        const float4 v = reinterpret_cast<const float4 *>(q)[off];
        auto *p = reinterpret_cast<__half2 *>(qhalf);
        p[off * 2] = __floats2half2_rn(v.x, v.y);
        p[off * 2 + 1] = __floats2half2_rn(v.z, v.w);
    }
    if (no_sink && t == 0 && i < heads) no_sink[i] = -CUDART_INF_F;
    const int end = first + t + 1;
    const int start = lo ? lo[t] : window > 0 ? max(0, end - window) : 0;
    const int count = nk ? nk[t] : max(0, end - start);
    if (lengths && i == 0) lengths[t] = count;
    if (indices && i < min(count, cap)) {
        int p = keys ? keys[size_t(t) * ldk + i] : start + i;
        if (ring > 0 && p >= 0) p %= ring;
        indices[size_t(t) * cap + i] = p;
    }
}
} // namespace

extern "C" int hy4_flashmla_supports_heads(int heads) {
    return kernel_base(heads) >= 0;
}

extern "C" int hy4_flashmla_q8_v1(const float *q, const uint16_t *kv, const int *keys, const int *lo, const int *nk,
                                  const float *sink, float *out, int t, int heads, int ldk, int ring, int rows,
                                  int cap, int first, int window, float scale, void *stream_ptr) {
    const int base = kernel_base(heads);
    if (!q || !kv || !out || t < 1 || t > 64 || base < 0 ||
        rows < 1 || ring < 0 || ring > rows || cap < 0 || (keys && ldk < cap)) {
        std::fprintf(stderr, "Hy4 FlashMLA invalid shape T=%d H=%d cap=%d ldk=%d ring=%d rows=%d\n",
                     t, heads, cap, ldk, ring, rows);
        return 1;
    }
    auto stream = static_cast<cudaStream_t>(stream_ptr);
    const Binding b = get_binding(stream);
    if (!b.ws) return 2;
    std::lock_guard<std::mutex> guard(b.ws->mutex);
    const bool gather = !keys || ring != 0;
    int nh = t * heads;
    // Tuned split dispatch for SM89 (80 SMs, 8-warp Q8_0 kernels):
    // - Prefill (t >= 16): splits=1 (zero _merge overhead; BH=32 on H=32/64 halves KV loads)
    // - Small-batch indexed decode (cap > 512, nh <= 64): splits=32 (saturates SMs)
    // - SWA decode/verify or T=4 H=32 (cap > 64, nh <= 256): splits=16
    // - Mid batch (cap > 32, nh <= 512): splits=4; else splits=1
    int splits = 1;
    if (t < 16 && cap > 32) {
        if (cap > 512 && nh <= 64) splits = 32;
        else if (cap > 64 && nh <= 256) splits = 16;
        else if (nh <= 512) splits = 4;
    }
    const size_t q_bytes = aligned(size_t(nh) * 576 * sizeof(__half));
    const size_t idx_bytes = gather ? aligned(size_t(t) * cap * sizeof(int)) : 0;
    const size_t len_bytes = aligned(size_t(t) * sizeof(int));
    const size_t lse_bytes = aligned(size_t(nh) * sizeof(float));
    const size_t part = splits > 1 ? size_t(splits) * nh : 0;
    const size_t acc_bytes = aligned(part * 512 * sizeof(float));
    const size_t stat_bytes = aligned(part * sizeof(float));
    if (!b.ws->reserve(q_bytes + idx_bytes + len_bytes + 256 + lse_bytes + acc_bytes + 2 * stat_bytes)) return 3;
    char *p = b.ws->data;
    auto *qh = reinterpret_cast<__half *>(p); p += q_bytes;
    auto *idx = reinterpret_cast<int *>(p); p += idx_bytes;
    auto *len = reinterpret_cast<int *>(p); p += len_bytes;
    auto *neg_inf = reinterpret_cast<float *>(p); p += 256;
    auto *lse = reinterpret_cast<float *>(p); p += lse_bytes;
    auto *acc = reinterpret_cast<float *>(p); p += acc_bytes;
    auto *m = reinterpret_cast<float *>(p); p += stat_bytes;
    auto *z = reinterpret_cast<float *>(p);
    const int width = std::max(heads * 576 / 4, gather ? cap : 0);
    prepare<<<dim3((width + 255) / 256, t), 256, 0, stream>>>(
        q, qh, keys, ldk, lo, nk, gather ? idx : nullptr, nk ? nullptr : len,
        sink ? nullptr : neg_inf, heads, cap, first, window, ring);
    if (!runtime_ok(cudaGetLastError(), "prepare inputs")) return 4;
    const int *index = gather ? idx : keys;
    const int *lengths = nk ? nk : len;
    const float *sinks = sink ? sink : neg_inf;
    int stride = gather ? cap : ldk;
    // Triton 3.6 includes two trailing scratch parameters (both zero-sized).
    void *unused = nullptr;
    if (splits == 1) {
        // Gluon _quantized_mla_kernel: (Q, K0, I0, L0, Sink, Out, Lse, IS00, NP0, scale, ROWS, N0, unused, unused)
        const int kid = base;
        void *args[] = {&qh, &kv, &index, &lengths, &sinks, &out, &lse, &stride, &rows, &scale, &t, &cap, &unused, &unused};
        return b.modules->launch(kid, t, heads / specs[kid].bh, 1, stream, args) ? 0 : 5;
    }
    const int variant = splits == 4 ? 1 : splits == 16 ? 2 : 3;
    const int kid = base + variant;
    const int mid = base + 3 + variant; // merge4=+4, merge16=+5, merge32=+6
    void *partial[] = {&qh, &kv, &index, &lengths, &acc, &m, &z, &stride, &t, &rows, &cap, &scale, &unused, &unused};
    if (!b.modules->launch(kid, t, heads / specs[kid].bh, splits, stream, partial)) return 5;
    void *merge[] = {&acc, &m, &z, &sinks, &out, &lse, &nh, &unused, &unused};
    return b.modules->launch(mid, nh, 4, 1, stream, merge) ? 0 : 6;
}
