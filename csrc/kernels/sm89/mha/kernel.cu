#include <cuda_runtime.h>

#include "flash.h"
#include "flash_bwd_preprocess_kernel.h"
#include "flash_bwd_kernel.h"
#include "flash_fwd_kernel.h"

namespace flash_mla_sm89 {

template<class Traits, bool Causal>
__global__ void forward_kernel(__grid_constant__ const Flash_fwd_params params) {
    compute_attn_1rowblock<Traits, false, Causal, false, false, false, true, false, false>(
        params, blockIdx.z, blockIdx.y, blockIdx.x);
}

template<bool Causal>
cudaError_t launch_forward(const Flash_fwd_params &p, cudaStream_t stream) {
    // Keeping Q in registers lets K and V reuse the Q shared memory.
    using Traits = Flash_fwd_kernel_traits<192, Causal ? 64 : 128, Causal ? 64 : 128,
                                           Causal ? 4 : 8, true, true, cutlass::bfloat16_t>;
    auto kernel = forward_kernel<Traits, Causal>;
    if constexpr (Traits::kSmemSize >= 48 * 1024) {
        auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           Traits::kSmemSize);
        if (status != cudaSuccess) return status;
    }
    const dim3 grid(cute::ceil_div(p.seqlen_q, Traits::kBlockM), p.h, p.b);
    kernel<<<grid, Traits::kNThreads, Traits::kSmemSize, stream>>>(p);
    return cudaGetLastError();
}

cudaError_t forward(const Flash_fwd_params &p, bool causal, cudaStream_t stream) {
    return causal ? launch_forward<true>(p, stream) : launch_forward<false>(p, stream);
}

using BackwardTraits = Flash_bwd_kernel_traits<192, 64, 64, 8, 4, 2, 4, true, true,
                                               cutlass::bfloat16_t>;

__global__ void prepare_backward(__grid_constant__ const Flash_bwd_params params) {
    compute_dot_do_o<true, BackwardTraits>(params);
}

template<bool Causal>
__global__ void backward_kernel(__grid_constant__ const Flash_bwd_params params) {
    compute_dq_dk_dv_seqk_parallel<BackwardTraits, false, Causal, false, false, false, true, false>(params);
}

__global__ void store_dq(__grid_constant__ const Flash_bwd_params params) {
    convert_dQ<BackwardTraits>(params, 1);
}

cudaError_t backward(const Flash_bwd_params &p, bool causal, cudaStream_t stream) {
    using T = BackwardTraits;
    auto kernel = causal ? backward_kernel<true> : backward_kernel<false>;
    auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       T::kSmemSize1colblock);
    if (status != cudaSuccess) return status;
    const dim3 query_tiles(cute::ceil_div(p.seqlen_q, T::kBlockM), p.b, p.h);
    const dim3 key_tiles(cute::ceil_div(p.seqlen_k, T::kBlockN), p.b, p.h);
    prepare_backward<<<query_tiles, T::kNThreads, 0, stream>>>(p);
    kernel<<<key_tiles, T::kNThreads, T::kSmemSize1colblock, stream>>>(p);
    store_dq<<<query_tiles, T::kNThreads, T::kSmemdQSize, stream>>>(p);
    return cudaGetLastError();
}

} // namespace flash_mla_sm89
