#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <cuda_runtime_api.h>
#include "flash.h"

namespace flash_mla_sm89 {

constexpr int max_grid_axis = 65535;

cudaError_t forward(const Flash_fwd_params &, bool, cudaStream_t);
cudaError_t backward(const Flash_bwd_params &, bool, cudaStream_t);

template<class Params>
void launch_batches(Params p, int batch_limit, bool causal, cudaError_t (*launch)(const Params &, bool, cudaStream_t)) {
    const auto stream = c10::cuda::getCurrentCUDAStream();
    const int batches = p.b;
    for (int start = 0; start < batches; start += batch_limit) {
        p.b = std::min(batch_limit, batches - start);
        C10_CUDA_CHECK(launch(p, causal, stream));
        // Packed offsets stay absolute within Q/K/V and O/LSE.
        p.cu_seqlens_q += p.b;
        p.cu_seqlens_k += p.b;
    }
}

void fill_params(Flash_fwd_params &p, const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                 const at::Tensor &o, const at::Tensor &lse, const at::Tensor &cu_q,
                 const at::Tensor &cu_k, int max_q, int max_k, bool causal, float scale) {
    TORCH_CHECK(q.is_cuda() && k.device() == q.device() && v.device() == q.device()
                && cu_q.device() == q.device() && cu_k.device() == q.device()
                && o.device() == q.device() && lse.device() == q.device(), "Expected one CUDA device");
    for (const auto &t : {q, k, v}) {
        TORCH_CHECK(t.dim() == 3 && t.scalar_type() == at::kBFloat16 && t.stride(2) == 1
                    && t.stride(0) % 8 == 0 && t.stride(1) % 8 == 0
                    && reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
                    "Expected packed, 16-byte-aligned BF16 inputs");
    }
    TORCH_CHECK(q.size(2) == 192 && k.size(2) == 192 && v.size(2) == 128
                && k.size(1) > 0 && q.size(1) > 0 && q.size(1) <= max_grid_axis && q.size(1) % k.size(1) == 0
                && k.size(0) == v.size(0) && k.size(1) == v.size(1), "Invalid SM89 MHA dimensions");
    TORCH_CHECK(cu_q.dim() == 1 && cu_q.numel() >= 2 && cu_q.sizes() == cu_k.sizes()
                && cu_q.is_contiguous() && cu_k.is_contiguous() && max_q > 0 && max_k > 0,
                "Expected cumulative sequence lengths and positive sequence bounds");
    TORCH_CHECK(o.sizes() == at::IntArrayRef({q.size(0), q.size(1), 128}) && o.is_contiguous()
                && o.scalar_type() == at::kBFloat16 && lse.is_contiguous()
                && lse.sizes() == at::IntArrayRef({q.size(1), q.size(0)}), "Invalid saved output or LSE");
    p.q_ptr = q.data_ptr();
    p.k_ptr = k.data_ptr();
    p.v_ptr = v.data_ptr();
    p.o_ptr = o.data_ptr();
    p.softmax_lse_ptr = lse.data_ptr<float>();
    p.cu_seqlens_q = cu_q.data_ptr<int32_t>();
    p.cu_seqlens_k = cu_k.data_ptr<int32_t>();
    p.is_seqlens_k_cumulative = true;
    p.unpadded_lse = true;
    p.b = cu_q.numel() - 1;
    p.h = q.size(1);
    p.h_k = k.size(1);
    p.h_h_k_ratio = p.h / p.h_k;
    p.seqlen_q = max_q;
    p.seqlen_k = max_k;
    p.total_q = q.size(0);
    p.d = p.d_rounded = 192;
    p.q_row_stride = q.stride(0);
    p.k_row_stride = k.stride(0);
    p.v_row_stride = v.stride(0);
    p.o_row_stride = o.stride(0);
    p.q_head_stride = q.stride(1);
    p.k_head_stride = k.stride(1);
    p.v_head_stride = v.stride(1);
    p.o_head_stride = o.stride(1);
    p.scale_softmax = p.scale_softmax_rp_dropout = scale;
    p.scale_softmax_log2 = scale * 1.4426950408889634f;
    p.p_dropout = p.rp_dropout = 1.0f;
    p.window_size_left = -1;
    p.window_size_right = causal ? 0 : -1;
}

std::vector<at::Tensor> mha_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor cu_q,
                                    at::Tensor cu_k, int max_q, int max_k, bool causal, float scale) {
    c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty({q.size(0), q.size(1), 128}, q.options());
    auto lse = at::empty({q.size(1), q.size(0)}, q.options().dtype(at::kFloat));
    Flash_fwd_params p{};
    fill_params(p, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, causal, scale);
    launch_batches(p, max_grid_axis, causal, forward);
    return {out, lse};
}

std::vector<at::Tensor> mha_backward(at::Tensor grad, at::Tensor q, at::Tensor k, at::Tensor v,
                                     at::Tensor out, at::Tensor lse, at::Tensor cu_q, at::Tensor cu_k,
                                     int max_q, int max_k, bool causal, float scale) {
    c10::cuda::CUDAGuard guard(q.device());
    Flash_bwd_params p{};
    fill_params(p, q, k, v, out, lse, cu_q, cu_k, max_q, max_k, causal, scale);
    TORCH_CHECK(grad.device() == q.device() && grad.sizes() == out.sizes()
                && grad.scalar_type() == q.scalar_type(), "Invalid output gradient");
    grad = grad.contiguous();
    if (reinterpret_cast<uintptr_t>(grad.data_ptr()) % 16 != 0) {
        grad = grad.clone();
    }
    auto dq = at::empty(q.sizes(), q.options());
    auto dk = at::empty({k.size(0), p.h, 192}, q.options());
    auto dv = at::empty({v.size(0), p.h, 128}, q.options());
    // Tail padding keeps the last partial tile of one sequence out of the next.
    const int batch_limit = p.b <= max_grid_axis ? p.b : 256;
    int64_t padded = q.size(0) + 128 * int64_t(batch_limit);
    auto fp32 = q.options().dtype(at::kFloat);
    auto dq_accum = at::empty({padded, p.h, 192}, fp32);
    auto delta = at::empty({p.h, padded}, fp32);
    p.do_ptr = grad.data_ptr();
    p.dq_ptr = dq.data_ptr();
    p.dk_ptr = dk.data_ptr();
    p.dv_ptr = dv.data_ptr();
    p.dq_accum_ptr = dq_accum.data_ptr();
    p.dsoftmax_sum = delta.data_ptr();
    p.do_row_stride = grad.stride(0);
    p.do_head_stride = grad.stride(1);
    p.dq_row_stride = dq.stride(0);
    p.dq_head_stride = dq.stride(1);
    p.dk_row_stride = dk.stride(0);
    p.dk_head_stride = dk.stride(1);
    p.dv_row_stride = dv.stride(0);
    p.dv_head_stride = dv.stride(1);
    launch_batches(p, batch_limit, causal, backward);
    if (p.h_h_k_ratio > 1) {
        dk = dk.view({k.size(0), p.h_k, p.h_h_k_ratio, 192}).sum(2);
        dv = dv.view({v.size(0), p.h_k, p.h_h_k_ratio, 128}).sum(2);
    }
    return {dq, dk, dv};
}

} // namespace flash_mla_sm89

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &flash_mla_sm89::mha_forward);
    m.def("backward", &flash_mla_sm89::mha_backward);
}
