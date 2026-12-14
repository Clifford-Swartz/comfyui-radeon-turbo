// Native RDNA3 (gfx1100, Wave32) HIP C++ Superoptimization Kernels for ComfyUI Kino:
//  1. 1-Warp Register Fast Walsh-Hadamard Transform (FWHT-256, 0 LDS, 0 barriers)
//  2. Fused Activation [GELU(tanh)] + FWHT-256 + Row-wise INT8 Quantizer (padded to 128)
//  3. Unified GGML (Q3_K / Q4_K / Q5_K / Q6_K / Q8_0 / FP8 / FP16 / BF16) -> BF16 or FWHT-256 INT8 Unpacker
//  4. Double-Buffered 128x128x64 Native RDNA3 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
//     with stride-80 bank-conflict-free LDS, GROUP_M=8 96MB Infinity Cache swizzling,
//     and fused FP32 scale + bias -> coalesced BF16 epilogue (0 intermediate int32 HBM writes!)
//  5. Native RDNA3 Wave32 Mixed-Sign iu8_w32 SageAttention-2 (signed INT8 Q*K^T + unsigned UINT8 P * signed INT8 (V - V_mean))

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

using v4i32_amd = int __attribute__((ext_vector_type(4)));
using v8i32_amd = int __attribute__((ext_vector_type(8)));

namespace kino_gfx1100 {

// ============================================================================
// Device Helpers: 16-bit Float Trait (BF16 & FP16), Unaligned Global Loads, & RHT-256
// ============================================================================
template<typename T> struct FpTrait;
template<> struct FpTrait<__hip_bfloat16> {
    __device__ __forceinline__ static float to_f32(__hip_bfloat16 x) { return __bfloat162float(x); }
    __device__ __forceinline__ static __hip_bfloat16 from_f32(float x) { return __float2bfloat16(x); }
};
template<> struct FpTrait<__half> {
    __device__ __forceinline__ static float to_f32(__half x) { return __half2float(x); }
    __device__ __forceinline__ static __half from_f32(float x) { return __float2half(x); }
};

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
    uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return __half2float(*reinterpret_cast<const __half*>(&u));
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t mant = b & 0x7u;
    float res;
    if (exp == 0) {
        res = ldexpf((float)mant, -9);
    } else if (exp == 15 && mant == 7) {
        res = 0.0f;
    } else {
        res = ldexpf(1.0f + (float)mant * 0.125f, (int)exp - 7);
    }
    return sign ? -res : res;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Deterministic zero-mean Rademacher sign hash (+1 / -1) in {0..255} to eliminate positive-GELU DC spikes before FWHT-256!
__device__ __forceinline__ float rht256_sign_apply(float val, int lane, int j) {
    uint32_t idx = (uint32_t)(lane * 8 + j);
    // Murmur3-style avalanche bit mixer -> balanced 128 (+1) / 128 (-1) across idx in 0..255
    uint32_t h = (idx ^ 0x9E3779B9u) * 0x85EBCA6Bu;
    h ^= (h >> 13);
    uint32_t sign_bit = (h & 1u) << 31;
    uint32_t bits = __float_as_uint(val) ^ sign_bit;
    return __uint_as_float(bits);
}

// Orthonormal 256-point Randomized Walsh-Hadamard Transform (RHT-256) across 1 Wave32 warp (8 floats/lane)
__device__ __forceinline__ void fwht256_warp_f32(float v[8], int lane) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = rht256_sign_apply(v[j], lane, j);
    }
    // Stage 0: stride 1
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    // Stage 1: stride 2
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1;
        v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    // Stage 2: stride 4
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    // Stages 3..7: strides 8, 16, 32, 64, 128 via Wave32 lane XOR 1, 2, 4, 8, 16
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        bool upper = (lane & mask) != 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float partner = __shfl_xor(v[i], mask, 32);
            v[i] = upper ? (partner - v[i]) : (v[i] + partner);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= 0.0625f; // 1 / sqrt(256) = 1/16
    }
}

// Unpack 8 contiguous elements [lane*8 .. lane*8+7] of a 256-element super-block `kbx` for row `r`
__device__ __forceinline__ void unpack256_8_f32(
    const uint8_t* __restrict__ raw_ptr,
    int qtype, int r, int kbx, int K, int lane, float fp8_global_scale,
    float out_v[8]
) {
    if (qtype == 0) { // BF16 [N, K]
        const __hip_bfloat16* row = reinterpret_cast<const __hip_bfloat16*>(raw_ptr) + (size_t)r * K + kbx * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_v[j] = __bfloat162float(row[j]);
    } else if (qtype == 1) { // FP16 [N, K]
        const __half* row = reinterpret_cast<const __half*>(raw_ptr) + (size_t)r * K + kbx * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_v[j] = __half2float(row[j]);
    } else if (qtype == 2) { // FP8_E4M3FN [N, K]
        const uint8_t* row = raw_ptr + (size_t)r * K + kbx * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_v[j] = fp8_e4m3fn_to_f32(row[j]) * fp8_global_scale;
    } else if (qtype == 8) { // GGML Q8_0 (34 bytes per 32 elems -> 8 blocks per 256)
        int blocks_per_row = K >> 5;
        const uint8_t* row = raw_ptr + (size_t)r * blocks_per_row * 34;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int idx = lane * 8 + j;
            int sub8 = idx >> 5;
            int e32  = idx & 31;
            const uint8_t* b = row + (kbx * 8 + sub8) * 34;
            float d = load_f16_unaligned(b);
            int8_t q = reinterpret_cast<const int8_t*>(b + 2)[e32];
            out_v[j] = d * (float)q;
        }
    } else if (qtype == 12) { // GGML Q4_K (144 bytes per 256 elems)
        int sblks_per_row = K >> 8;
        const uint8_t* b = raw_ptr + ((size_t)r * sblks_per_row + kbx) * 144;
        float d    = load_f16_unaligned(b + 0);
        float dmin = load_f16_unaligned(b + 2);
        const uint8_t* scales = b + 4;
        const uint8_t* qs     = b + 16;
        int sub8 = (lane * 8) >> 5; // all 8 elems of a lane share the same 32-elem sub8!
        uint8_t sc, m;
        get_scale_min_k4(sub8, scales, sc, m);
        float d_sc = d * (float)sc;
        float d_m  = dmin * (float)m;
        int chunk  = sub8 >> 1;
        int shift  = (sub8 & 1) * 4;
        int base32 = (lane * 8) & 31;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = (qs[chunk * 32 + base32 + j] >> shift) & 0x0F;
            out_v[j] = d_sc * (float)q - d_m;
        }
    } else if (qtype == 13) { // GGML Q5_K (176 bytes per 256 elems)
        int sblks_per_row = K >> 8;
        const uint8_t* b = raw_ptr + ((size_t)r * sblks_per_row + kbx) * 176;
        float d    = load_f16_unaligned(b + 0);
        float dmin = load_f16_unaligned(b + 2);
        const uint8_t* scales = b + 4;
        const uint8_t* qh     = b + 16;
        const uint8_t* qs     = b + 48;
        int sub8 = (lane * 8) >> 5;
        uint8_t sc, m;
        get_scale_min_k4(sub8, scales, sc, m);
        float d_sc = d * (float)sc;
        float d_m  = dmin * (float)m;
        int chunk  = sub8 >> 1;
        int shift  = (sub8 & 1) * 4;
        int base32 = (lane * 8) & 31;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int e32  = base32 + j;
            int ql_v = (qs[chunk * 32 + e32] >> shift) & 0x0F;
            int qh_v = ((qh[e32] >> sub8) & 1) << 4;
            out_v[j] = d_sc * (float)(ql_v | qh_v) - d_m;
        }
    } else if (qtype == 14) { // GGML Q6_K (210 bytes per 256 elems)
        int sblks_per_row = K >> 8;
        const uint8_t* b = raw_ptr + ((size_t)r * sblks_per_row + kbx) * 210;
        const uint8_t* ql     = b + 0;
        const uint8_t* qh     = b + 128;
        const int8_t*  scales = reinterpret_cast<const int8_t*>(b + 192);
        float d = load_f16_unaligned(b + 208);
        int idx0  = lane * 8;
        int ip    = idx0 >> 7;
        int qg    = (idx0 & 127) >> 5;
        int sub16 = idx0 >> 4;
        int e32_0 = idx0 & 31;
        float sc  = d * (float)scales[sub16];
        int ql_sh = (qg >= 2) ? 4 : 0;
        int qh_sh = 2 * qg;
        const uint8_t* ql_p = ql + ip * 64 + (qg & 1) * 32 + e32_0;
        const uint8_t* qh_p = qh + ip * 32 + e32_0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int ql_v = (ql_p[j] >> ql_sh) & 0x0F;
            int qh_v = ((qh_p[j] >> qh_sh) & 0x03) << 4;
            out_v[j] = sc * (float)((ql_v | qh_v) - 32);
        }
    } else if (qtype == 11) { // GGML Q3_K (110 bytes per 256 elems)
        int sblks_per_row = K >> 8;
        const uint8_t* b = raw_ptr + ((size_t)r * sblks_per_row + kbx) * 110;
        const uint8_t* hmask  = b + 0;
        const uint8_t* qs     = b + 32;
        const uint8_t* scales = b + 96;
        float d = load_f16_unaligned(b + 108);
        int idx0  = lane * 8;
        int sub16 = idx0 >> 4;
        int sub8  = idx0 >> 5;
        int ip    = idx0 >> 7;
        int qg    = (idx0 & 127) >> 5;
        int e32_0 = idx0 & 31;
        int ls = (scales[sub16 & 7] >> ((sub16 >> 3) * 4)) & 0x0F;
        int hs = (scales[8 + (sub16 & 3)] >> ((sub16 >> 2) * 2)) & 0x03;
        float sc = d * (float)((ls | (hs << 4)) - 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int e32  = e32_0 + j;
            int ql_v = (qs[ip * 32 + e32] >> (2 * qg)) & 0x03;
            int qh_v = ((hmask[e32] >> sub8) & 1) << 2;
            out_v[j] = sc * (float)((ql_v | qh_v) - 4);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) out_v[j] = 0.0f;
    }
}

// ============================================================================
// Kernel 1: Fused Activation [Optional GELU(tanh)] + FWHT-256 + Rowwise INT8
// Single-pass via 32KB LDS buffer (__hip_bfloat16 s_buf[16384] supports K up to 16384!)
// Grid: (M_pad), Block: (256 = 8 Wave32 warps)
// ============================================================================
template<typename T, bool APPLY_GELU, bool USE_FWHT>
__global__ void __launch_bounds__(256) k_quantize_act_16_int8(
    const T* __restrict__ X,
    int8_t* __restrict__ X_i8,
    float* __restrict__ X_scale,
    int M, int M_pad, int K
) {
    int row = blockIdx.x;
    if (row >= M_pad) return;
    int tid = threadIdx.x;
    if (row >= M) {
        int8_t* dst = X_i8 + (size_t)row * K;
        for (int k = tid * 16; k < K; k += 256 * 16) {
            *reinterpret_cast<int4*>(dst + k) = make_int4(0, 0, 0, 0);
        }
        if (tid == 0) X_scale[row] = 0.0f;
        return;
    }

    __shared__ __hip_bfloat16 s_rot[16384];
    __shared__ float s_wmax[8];

    int wid  = tid >> 5;
    int lane = tid & 31;
    const T* src = X + (size_t)row * K;
    float local_max = 0.0f;

    if constexpr (USE_FWHT) {
        int n_chunks = K >> 8; // K / 256
        for (int c = wid; c < n_chunks; c += 8) {
            int base = c * 256 + lane * 8;
            uint4 raw = *reinterpret_cast<const uint4*>(src + base);
            const T* b16 = reinterpret_cast<const T*>(&raw);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = FpTrait<T>::to_f32(b16[j]);
                if constexpr (APPLY_GELU) val = gelu_tanh_f32(val);
                v[j] = val;
            }
            fwht256_warp_f32(v, lane);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                local_max = fmaxf(local_max, fabsf(v[j]));
                s_rot[base + j] = __float2bfloat16(v[j]);
            }
        }
    } else {
        for (int k = tid * 8; k < K; k += 256 * 8) {
            uint4 raw = *reinterpret_cast<const uint4*>(src + k);
            const T* b16 = reinterpret_cast<const T*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float val = FpTrait<T>::to_f32(b16[j]);
                if constexpr (APPLY_GELU) val = gelu_tanh_f32(val);
                local_max = fmaxf(local_max, fabsf(val));
                s_rot[k + j] = __float2bfloat16(val);
            }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    if (lane == 0) s_wmax[wid] = local_max;
    __syncthreads();

    float row_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, s_wmax[w]);

    float scale = row_max * (1.0f / 127.0f);
    float inv_s = (row_max > 1e-12f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0) X_scale[row] = scale;

    int8_t* dst = X_i8 + (size_t)row * K;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float val = __bfloat162float(s_rot[k + j]);
            int q = __float2int_rn(val * inv_s);
            q8[j] = (int8_t)max(-127, min(127, q));
        }
        *reinterpret_cast<uint2*>(dst + k) = *reinterpret_cast<const uint2*>(q8);
    }
}

// ============================================================================
// Kernel 2A: Fast GGML / FP8 / BF16 -> FWHT-256 -> Rowwise INT8 Weight Unpacker
// Grid: (N_pad), Block: (256 = 8 Wave32 warps)
// ============================================================================
template<bool USE_FWHT>
__global__ void __launch_bounds__(256) k_unpack_weight_to_int8(
    const uint8_t* __restrict__ W_raw,
    int8_t* __restrict__ W_i8,
    float* __restrict__ W_scale,
    int qtype, int N, int N_pad, int K, float fp8_global_scale
) {
    int row = blockIdx.x;
    if (row >= N_pad) return;
    int tid = threadIdx.x;
    if (row >= N) {
        int8_t* dst = W_i8 + (size_t)row * K;
        for (int k = tid * 16; k < K; k += 256 * 16) {
            *reinterpret_cast<int4*>(dst + k) = make_int4(0, 0, 0, 0);
        }
        if (tid == 0) W_scale[row] = 0.0f;
        return;
    }

    __shared__ __hip_bfloat16 s_rot[16384];
    __shared__ float s_wmax[8];

    int wid  = tid >> 5;
    int lane = tid & 31;
    int n_chunks = K >> 8;
    float local_max = 0.0f;

    for (int c = wid; c < n_chunks; c += 8) {
        float v[8];
        unpack256_8_f32(W_raw, qtype, row, c, K, lane, fp8_global_scale, v);
        if constexpr (USE_FWHT) {
            fwht256_warp_f32(v, lane);
        }
        int base = c * 256 + lane * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            local_max = fmaxf(local_max, fabsf(v[j]));
            s_rot[base + j] = __float2bfloat16(v[j]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 32));
    }
    if (lane == 0) s_wmax[wid] = local_max;
    __syncthreads();

    float row_max = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) row_max = fmaxf(row_max, s_wmax[w]);

    float scale = row_max * (1.0f / 127.0f);
    float inv_s = (row_max > 1e-12f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0) W_scale[row] = scale;

    int8_t* dst = W_i8 + (size_t)row * K;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float val = __bfloat162float(s_rot[k + j]);
            int q = __float2int_rn(val * inv_s);
            q8[j] = (int8_t)max(-127, min(127, q));
        }
        *reinterpret_cast<uint2*>(dst + k) = *reinterpret_cast<const uint2*>(q8);
    }
}

// ============================================================================
// Kernel 2B: Fast GGML -> BF16 Direct Unpacker (for small non-256 layers / embeddings)
// Grid: (N, ceil(K / 256 / 8)), Block: (256 = 8 warps)
// ============================================================================
template<typename T>
__global__ void __launch_bounds__(256) k_unpack_ggml_to_16(
    const uint8_t* __restrict__ W_raw,
    T* __restrict__ W_out,
    int qtype, int N, int K, float fp8_global_scale
) {
    int row  = blockIdx.x;
    if (row >= N) return;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int c    = blockIdx.y * 8 + wid;
    if (c >= (K >> 8)) return;

    float v[8];
    unpack256_8_f32(W_raw, qtype, row, c, K, lane, fp8_global_scale, v);
    T out8[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) out8[j] = FpTrait<T>::from_f32(v[j]);
    *reinterpret_cast<uint4*>(W_out + (size_t)row * K + c * 256 + lane * 8) =
        *reinterpret_cast<const uint4*>(out8);
}

// ============================================================================
// Kernel 3: Double-Buffered 128x256x32 Native RDNA3 (gfx1100) INT8 WMMA GEMM
//  - BM=128, BN=256, BK=32, 256 threads (8 Wave32 warps in 2x4 warp layout -> 64x64 = 16 tiles/warp!)
//  - 16 WMMAs per 8 LDS v4i32 loads (2.0 WMMAs/load!), Stride-48 LDS -> 0 bank conflicts!
//  - GROUP_M=8 swizzling -> maximizes 96 MB Infinity Cache hit rate!
//  - Fused FP32 scale + optional FP32 bias -> coalesced BF16 output!
// ============================================================================
template<typename T>
__global__ void __launch_bounds__(256, 2) k_wmma_int8_gemm_gfx1100(
    const int8_t* __restrict__ A,        // [M_pad (mult 128), K (mult 32)]
    const int8_t* __restrict__ B,        // [N_pad (mult 256), K (mult 32)]
    const float* __restrict__ x_scale,   // [M_pad]
    const float* __restrict__ w_scale,   // [N_pad]
    const float* __restrict__ bias_f32,  // [N] or nullptr
    T* __restrict__ C,                   // [M, N] (BF16 or FP16!)
    int M, int N, int K, int num_pid_m, int num_pid_n
) {
    constexpr int GROUP_M = 8;
    int pid = blockIdx.x;
    int num_pid_in_group = GROUP_M * num_pid_n;
    int group_id = pid / num_pid_in_group;
    int first_pid_m = group_id * GROUP_M;
    int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    int pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    int pid_n = (pid % num_pid_in_group) / group_size_m;

    __shared__ alignas(16) int8_t sA[2][128][48];
    __shared__ alignas(16) int8_t sB[2][256][48];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int l16  = lane & 15;
    int half = lane >> 4;
    int wm   = wid >> 2; // 0..1 (64 M rows per warp)
    int wn   = wid & 3;  // 0..3 (64 N cols per warp)

    int la_row = tid >> 1;         // 0..127
    int la_col = (tid & 1) << 4;   // 0 or 16
    const int8_t* gA_base = A + (size_t)(pid_m * 128 + la_row) * K + la_col;

    int lb_row = tid;              // 0..255
    const int8_t* gB_base = B + (size_t)(pid_n * 256 + lb_row) * K;

    v8i32_amd acc[4][4];
    const v8i32_amd zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) acc[im][in] = zero8;
    }

    {
        int4 a0 = *reinterpret_cast<const int4*>(gA_base);
        int4 b0 = *reinterpret_cast<const int4*>(gB_base + 0);
        int4 b1 = *reinterpret_cast<const int4*>(gB_base + 16);
        *reinterpret_cast<int4*>(&sA[0][la_row][la_col]) = a0;
        *reinterpret_cast<int4*>(&sB[0][lb_row][0])      = b0;
        *reinterpret_cast<int4*>(&sB[0][lb_row][16])     = b1;
    }
    __syncthreads();

    int buf = 0;
    for (int k0 = 0; k0 < K; k0 += 32) {
        int next_k = k0 + 32;
        int4 na0, nb0, nb1;
        if (next_k < K) {
            na0 = *reinterpret_cast<const int4*>(gA_base + next_k);
            nb0 = *reinterpret_cast<const int4*>(gB_base + next_k + 0);
            nb1 = *reinterpret_cast<const int4*>(gB_base + next_k + 16);
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            v4i32_amd a_frag[4];
            v4i32_amd b_frag[4];
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                a_frag[im] = *reinterpret_cast<const v4i32_amd*>(&sA[buf][wm * 64 + im * 16 + l16][ks * 16]);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                b_frag[in] = *reinterpret_cast<const v4i32_amd*>(&sB[buf][wn * 64 + in * 16 + l16][ks * 16]);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                #pragma unroll
                for (int in = 0; in < 4; ++in) {
                    acc[im][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, a_frag[im], true, b_frag[in], acc[im][in], false
                    );
                }
            }
        }

        if (next_k < K) {
            int nbuf = buf ^ 1;
            *reinterpret_cast<int4*>(&sA[nbuf][la_row][la_col]) = na0;
            *reinterpret_cast<int4*>(&sB[nbuf][lb_row][0])      = nb0;
            *reinterpret_cast<int4*>(&sB[nbuf][lb_row][16])     = nb1;
            __syncthreads();
            buf = nbuf;
        }
    }

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        int m_base = pid_m * 128 + wm * 64 + im * 16;
        float xs[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int row = m_base + 2 * e + half;
            xs[e] = (row < M) ? x_scale[row] : 0.0f;
        }
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int col = pid_n * 256 + wn * 64 + in * 16 + l16;
            if (col < N) {
                float ws = w_scale[col];
                float bv = bias_f32 ? bias_f32[col] : 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int row = m_base + 2 * e + half;
                    if (row < M) {
                        float val = (float)acc[im][in][e] * (xs[e] * ws) + bv;
                        C[(size_t)row * N + col] = FpTrait<T>::from_f32(val);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Kernel 4: Native RDNA3 Wave32 Mixed-Sign iu8_w32 SageAttention-2 (D = 128)
//  - Q_i8: [B*H, S_pad, 128] int8 + Q_scale [B*H, S_pad] float
//  - K_i8: [B*H, S_pad, 128] int8 + K_scale [B*H, S_pad] float (pre-smoothed K - K_mean!)
//  - Vt_i8: [B*H, 128, S_pad] int8 + V_scale [B*H, 128] float + V_mean [B*H, 128] float
//  - Optional block-sparse LUT: [B*H, M_BLOCKS, topk] int32 (or nullptr for 100% dense!)
//  - Output O_bf16: [B, S, H, 128] BLHD directly (0 transpose copies!)
// ============================================================================
template<typename T>
__global__ void __launch_bounds__(256) k_quantize_qk_blhd_int8(
    const T* __restrict__ X,              // [B, S, H, 128]
    const float* __restrict__ mean_bh_d,  // [B*H, 128] or nullptr
    int8_t* __restrict__ X_i8,            // [B*H, S_pad, 128]
    float* __restrict__ X_scale,          // [B*H, S_pad]
    int B, int S, int S_pad, int H, float extra_scale
) {
    int s_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int bh    = blockIdx.y;
    if (s_idx >= S_pad) return;
    int lane  = threadIdx.x & 31;
    int8_t* dst = X_i8 + ((size_t)bh * S_pad + s_idx) * 128;

    if (s_idx >= S) {
        *reinterpret_cast<int*>(dst + lane * 4) = 0;
        if (lane == 0) X_scale[(size_t)bh * S_pad + s_idx] = 0.0f;
        return;
    }

    int b = bh / H;
    int h = bh % H;
    const T* src = X + (((size_t)b * S + s_idx) * H + h) * 128 + lane * 4;
    uint2 raw = *reinterpret_cast<const uint2*>(src);
    const T* b16 = reinterpret_cast<const T*>(&raw);

    float v[4];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float val = FpTrait<T>::to_f32(b16[j]);
        if (mean_bh_d) val -= mean_bh_d[bh * 128 + lane * 4 + j];
        val *= extra_scale;
        v[j] = val;
        amax = fmaxf(amax, fabsf(val));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    float sc    = amax * (1.0f / 127.0f);
    float inv_s = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) X_scale[(size_t)bh * S_pad + s_idx] = sc;

    int8_t q[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = (int8_t)max(-127, min(127, __float2int_rn(v[j] * inv_s)));
    }
    *reinterpret_cast<int*>(dst + lane * 4) = *reinterpret_cast<const int*>(q);
}

// Transpose & per-channel quantize V [B, S, H, 128] -> Vt_i8 [B*H, 128, S_pad]
// Grid: (ceil(S_pad / 32), B*H), Block: (256 = 8 warps, each processes 16 D-channels x 32 S-tokens via LDS)
template<typename T>
__global__ void __launch_bounds__(256) k_transpose_quantize_v_blhd(
    const T* __restrict__ V,              // [B, S, H, 128]
    const float* __restrict__ v_mean,     // [B*H, 128]
    const float* __restrict__ v_amax,     // [B*H, 128]
    int8_t* __restrict__ Vt_i8,           // [B*H, 128, S_pad]
    float* __restrict__ v_scale,          // [B*H, 128]
    int S, int S_pad, int H
) {
    __shared__ int8_t s_tile[32][132]; // [32 tokens][128 dims + 4 pad]
    int s_base = blockIdx.x * 32;
    int bh     = blockIdx.y;
    int b      = bh / H;
    int h      = bh % H;
    int tid    = threadIdx.x;

    if (blockIdx.x == 0 && tid < 128) {
        v_scale[bh * 128 + tid] = v_amax[bh * 128 + tid] * (1.0f / 127.0f);
    }

    // 256 threads load 32 tokens x 128 dims = 4096 elems -> 16 elems (4 x 4) per thread
    for (int idx = tid * 4; idx < 32 * 128; idx += 256 * 4) {
        int st = idx >> 7;
        int d0 = idx & 127;
        int s_abs = s_base + st;
        if (s_abs < S) {
            const T* src = V + (((size_t)b * S + s_abs) * H + h) * 128 + d0;
            uint2 raw = *reinterpret_cast<const uint2*>(src);
            const T* b16 = reinterpret_cast<const T*>(&raw);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = d0 + j;
                float val = FpTrait<T>::to_f32(b16[j]) - v_mean[bh * 128 + d];
                float am  = v_amax[bh * 128 + d];
                float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
                s_tile[st][d] = (int8_t)max(-127, min(127, __float2int_rn(val * inv)));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) s_tile[st][d0 + j] = 0;
        }
    }
    __syncthreads();

    // Write coalesced [128, 32] into Vt_i8[bh, d, s_base + 0..31]
    // 256 threads -> d = tid >> 1 (0..127), s_half = (tid & 1) * 16 (0 or 16)
    int d_out  = tid >> 1;
    int s_off  = (tid & 1) << 4;
    int8_t out16[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) out16[i] = s_tile[s_off + i][d_out];
    int8_t* dst = Vt_i8 + ((size_t)bh * 128 + d_out) * S_pad + s_base + s_off;
    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(out16);
}

// Main Mixed-Sign iu8_w32 SageAttention-2 Kernel (BM = 64, 4 Wave32 warps, 3 blocks/WGP latency hiding!):
// Grid: (M_BLOCKS = S_pad / 64, B * H), Block: (128 = 4 Wave32 warps, each warp = 16 query rows!)
template<typename T>
__global__ void __launch_bounds__(128, 3) k_sage2_iu8_attn_d128_gfx1100(
    const int8_t* __restrict__ Q_i8,      // [B*H, S_pad, 128]
    const float* __restrict__ Q_scale,    // [B*H, S_pad]
    const int8_t* __restrict__ K_i8,      // [B*H, S_pad, 128]
    const float* __restrict__ K_scale,    // [B*H, S_pad]
    const int8_t* __restrict__ Vt_i8,     // [B*H, 128, S_pad]
    const float* __restrict__ V_scale,    // [B*H, 128]
    const float* __restrict__ V_mean,     // [B*H, 128]
    const int32_t* __restrict__ LUT,      // [B*H, M_BLOCKS, topk] or nullptr
    T* __restrict__ Out,                  // [B, S, H, 128]
    int S, int S_pad, int H, int M_BLOCKS, int topk
) {
    __shared__ alignas(16) int8_t  sK[64][144];   // 9.0 KB (stride 144 -> 0 bank conflicts!)
    __shared__ alignas(16) int8_t  sVt[128][80];  // 10.0 KB (stride 80  -> 0 bank conflicts!)
    __shared__ float               sK_sc[64];     // 256 B
    __shared__ alignas(16) uint8_t sP[4][16][80]; // 5.0 KB per-warp unsigned [0..255] P staging (24.25 KB -> 3 blocks/WGP!)

    int m_blk = blockIdx.x;
    int bh    = blockIdx.y;
    int b     = bh / H;
    int h     = bh % H;
    int tid   = threadIdx.x;
    int wm    = tid >> 5;   // 0..3
    int lane  = tid & 31;
    int l16   = lane & 15;
    int half  = lane >> 4;

    int q_row_base = m_blk * 64 + wm * 16;

    // Load Q [16 x 128] permanently into registers (8 v4i32_amd = 32 VGPRs)!
    v4i32_amd q_reg[8];
    const int8_t* gQ = Q_i8 + ((size_t)bh * S_pad + q_row_base + l16) * 128;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        q_reg[kd] = *reinterpret_cast<const v4i32_amd*>(gQ + kd * 16);
    }

    // Preload Q_scale for the 8 rows [2*e + half] owned by this lane
    float qs_reg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int qr = q_row_base + 2 * e + half;
        qs_reg[e] = (qr < S) ? Q_scale[(size_t)bh * S_pad + qr] : 0.0f;
    }

    float m_i[8];
    float l_i[8];
    float o_acc[8][8]; // [id = 0..7][e = 0..7]
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        m_i[e] = -1e30f;
        l_i[e] = 0.0f;
    }
    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[id][e] = 0.0f;
    }

    const v8i32_amd zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
    constexpr float LOG2E = 1.4426950408889634f;
    const int32_t* lut_ptr = LUT ? (LUT + ((size_t)bh * M_BLOCKS + m_blk) * topk) : nullptr;
    const int8_t* gK_bh  = K_i8  + (size_t)bh * S_pad * 128;
    const float*  gKs_bh = K_scale + (size_t)bh * S_pad;
    const int8_t* gVt_bh = Vt_i8 + (size_t)bh * 128 * S_pad;

    for (int step = 0; step < topk; ++step) {
        int n_blk = lut_ptr ? lut_ptr[step] : step;
        int k_start = n_blk * 64;

        // Cooperatively load sK [64][128] (128 threads -> 64B = 4 x int4 per thread)
        {
            int kr  = tid >> 1;        // 0..63
            int kc0 = (tid & 1) << 6;  // 0 or 64
            const int8_t* src = gK_bh + (size_t)(k_start + kr) * 128 + kc0;
            *reinterpret_cast<int4*>(&sK[kr][kc0 + 0])  = *reinterpret_cast<const int4*>(src + 0);
            *reinterpret_cast<int4*>(&sK[kr][kc0 + 16]) = *reinterpret_cast<const int4*>(src + 16);
            *reinterpret_cast<int4*>(&sK[kr][kc0 + 32]) = *reinterpret_cast<const int4*>(src + 32);
            *reinterpret_cast<int4*>(&sK[kr][kc0 + 48]) = *reinterpret_cast<const int4*>(src + 48);
            if (tid < 64) sK_sc[tid] = gKs_bh[k_start + tid];
        }
        // Cooperatively load sVt [128][64] (128 threads -> 1 row of 64B = 4 x int4 per thread)
        {
            const int8_t* src = gVt_bh + (size_t)tid * S_pad + k_start;
            *reinterpret_cast<int4*>(&sVt[tid][0])  = *reinterpret_cast<const int4*>(src + 0);
            *reinterpret_cast<int4*>(&sVt[tid][16]) = *reinterpret_cast<const int4*>(src + 16);
            *reinterpret_cast<int4*>(&sVt[tid][32]) = *reinterpret_cast<const int4*>(src + 32);
            *reinterpret_cast<int4*>(&sVt[tid][48]) = *reinterpret_cast<const int4*>(src + 48);
        }
        __syncthreads();

        // 1. Q * K^T (16 x 64 via 4 x 8 = 32 signed INT8 WMMAs at 246 TOPS!)
        v8i32_amd c_qk[4];
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) c_qk[jn] = zero8;

        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            v4i32_amd qf = q_reg[kd];
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                v4i32_amd kf = *reinterpret_cast<const v4i32_amd*>(&sK[jn * 16 + l16][kd * 16]);
                c_qk[jn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, qf, true, kf, c_qk[jn], false);
            }
        }

        // 2. Online Softmax + UINT8 [0..255] Quantization of P
        float ks_col[4];
        bool  valid_col[4];
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            int col_abs = k_start + jn * 16 + l16;
            ks_col[jn]    = sK_sc[jn * 16 + l16];
            valid_col[jn] = (col_abs < S);
        }

        float alpha_row[8];
        float scale_pv[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            float s_val[4];
            float local_m = -1e30f;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                float sc = valid_col[jn] ? ((float)c_qk[jn][e] * (qs_reg[e] * ks_col[jn]) * LOG2E) : -1e30f;
                s_val[jn] = sc;
                local_m = fmaxf(local_m, sc);
            }
            // Reduce max across the 16 lanes of this half-warp (lanes 0..15 or 16..31)!
            #pragma unroll
            for (int mask = 1; mask <= 8; mask <<= 1) {
                local_m = fmaxf(local_m, __shfl_xor(local_m, mask, 32));
            }
            float new_m = fmaxf(m_i[e], local_m);
            float alpha = (m_i[e] > -1e25f) ? exp2f(m_i[e] - new_m) : 0.0f;
            float beta  = (local_m > -1e25f) ? exp2f(local_m - new_m) : 0.0f;
            alpha_row[e] = alpha;
            scale_pv[e]  = beta * (1.0f / 255.0f);

            float p_sum_u8 = 0.0f;
            int r_local = 2 * e + half;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                float p_loc = (valid_col[jn] && local_m > -1e25f) ? exp2f(s_val[jn] - local_m) : 0.0f;
                uint32_t pu8 = min(255u, (uint32_t)__float2int_rn(p_loc * 255.0f));
                p_sum_u8 += (float)pu8;
                sP[wm][r_local][jn * 16 + l16] = (uint8_t)pu8;
            }
            #pragma unroll
            for (int mask = 1; mask <= 8; mask <<= 1) {
                p_sum_u8 += __shfl_xor(p_sum_u8, mask, 32);
            }
            l_i[e] = l_i[e] * alpha + p_sum_u8 * scale_pv[e];
            m_i[e] = new_m;
        }
        // sP[wm] is strictly private to Wave32 warp wm -> flush wave LDS writes without blocking sibling warps!
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        // 3. P (unsigned uint8 [0..255]) * V (signed int8 [-127..127]) via 32 mixed-sign iu8_w32 WMMAs!
        v4i32_amd p_frag[4];
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            p_frag[jn] = *reinterpret_cast<const v4i32_amd*>(&sP[wm][l16][jn * 16]);
        }

        #pragma unroll
        for (int id = 0; id < 8; ++id) {
            v8i32_amd c_pv = zero8;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                v4i32_amd vf = *reinterpret_cast<const v4i32_amd*>(&sVt[id * 16 + l16][jn * 16]);
                c_pv = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    false /* A is UNSIGNED uint8 P! */, p_frag[jn],
                    true  /* B is SIGNED int8 V! */,    vf,
                    c_pv, false
                );
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                o_acc[id][e] = o_acc[id][e] * alpha_row[e] + (float)c_pv[e] * scale_pv[e];
            }
        }
        __syncthreads();
    }

    // 4. Coalesced BLHD BF16 Epilogue (+ exact V_mean recovery!)
    float inv_l[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        inv_l[e] = (l_i[e] > 1e-20f) ? (1.0f / l_i[e]) : 0.0f;
    }

    #pragma unroll
    for (int id = 0; id < 8; ++id) {
        int d_col = id * 16 + l16;
        float vs = V_scale[bh * 128 + d_col];
        float vm = V_mean[bh * 128 + d_col];
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int qr = q_row_base + 2 * e + half;
            if (qr < S) {
                float val = (o_acc[id][e] * inv_l[e]) * vs + vm;
                Out[(((size_t)b * S + qr) * H + h) * 128 + d_col] = FpTrait<T>::from_f32(val);
            }
        }
    }
}

template<typename T>
__global__ void __launch_bounds__(256) k_kv_mean_amax_blhd(
    const T* __restrict__ K,              // [B, S, H, 128]
    const T* __restrict__ V,              // [B, S, H, 128]
    float* __restrict__ K_mean,           // [B*H, 128]
    float* __restrict__ V_mean,           // [B*H, 128]
    float* __restrict__ V_amax,           // [B*H, 128]
    int S, int H
) {
    __shared__ float s_ksum[8][128];
    __shared__ float s_vsum[8][128];
    __shared__ float s_vmax[8][128];

    int bh   = blockIdx.x;
    int b    = bh / H;
    int h    = bh % H;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31 -> handles d0 = lane * 4 .. lane * 4 + 3
    int d0   = lane * 4;

    float k_acc[4] = {0.f, 0.f, 0.f, 0.f};
    float v_acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int s = wid; s < S; s += 8) {
        size_t off = (((size_t)b * S + s) * H + h) * 128 + d0;
        uint2 kraw = *reinterpret_cast<const uint2*>(K + off);
        uint2 vraw = *reinterpret_cast<const uint2*>(V + off);
        const T* kb = reinterpret_cast<const T*>(&kraw);
        const T* vb = reinterpret_cast<const T*>(&vraw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            k_acc[j] += FpTrait<T>::to_f32(kb[j]);
            v_acc[j] += FpTrait<T>::to_f32(vb[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s_ksum[wid][d0 + j] = k_acc[j];
        s_vsum[wid][d0 + j] = v_acc[j];
    }
    __syncthreads();

    float inv_s = 1.0f / (float)max(1, S);
    if (tid < 128) {
        float ks = 0.f, vs = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            ks += s_ksum[w][tid];
            vs += s_vsum[w][tid];
        }
        float km = ks * inv_s;
        float vm = vs * inv_s;
        K_mean[bh * 128 + tid] = km;
        V_mean[bh * 128 + tid] = vm;
        s_vsum[0][tid] = vm;
    }
    __syncthreads();

    float vm_loc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) vm_loc[j] = s_vsum[0][d0 + j];
    float vmax_loc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int s = wid; s < S; s += 8) {
        size_t off = (((size_t)b * S + s) * H + h) * 128 + d0;
        uint2 vraw = *reinterpret_cast<const uint2*>(V + off);
        const T* vb = reinterpret_cast<const T*>(&vraw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vmax_loc[j] = fmaxf(vmax_loc[j], fabsf(FpTrait<T>::to_f32(vb[j]) - vm_loc[j]));
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) s_vmax[wid][d0 + j] = vmax_loc[j];
    __syncthreads();

    if (tid < 128) {
        float am = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) am = fmaxf(am, s_vmax[w][tid]);
        V_amax[bh * 128 + tid] = am;
    }
}

} // namespace kino_gfx1100

// ============================================================================
// C++ / PyBind11 Entrypoints
// ============================================================================
template<typename T>
static void launch_quantize_act_16(const T* ptr, torch::Tensor& X_i8, torch::Tensor& X_scale, int M, int M_pad, int K, bool apply_gelu, bool fwht_ok, hipStream_t stream) {
    if (apply_gelu) {
        if (fwht_ok) kino_gfx1100::k_quantize_act_16_int8<T, true, true><<<M_pad, 256, 0, stream>>>(ptr, X_i8.data_ptr<int8_t>(), X_scale.data_ptr<float>(), M, M_pad, K);
        else         kino_gfx1100::k_quantize_act_16_int8<T, true, false><<<M_pad, 256, 0, stream>>>(ptr, X_i8.data_ptr<int8_t>(), X_scale.data_ptr<float>(), M, M_pad, K);
    } else {
        if (fwht_ok) kino_gfx1100::k_quantize_act_16_int8<T, false, true><<<M_pad, 256, 0, stream>>>(ptr, X_i8.data_ptr<int8_t>(), X_scale.data_ptr<float>(), M, M_pad, K);
        else         kino_gfx1100::k_quantize_act_16_int8<T, false, false><<<M_pad, 256, 0, stream>>>(ptr, X_i8.data_ptr<int8_t>(), X_scale.data_ptr<float>(), M, M_pad, K);
    }
}

void quantize_act_int8(
    torch::Tensor X_in,
    torch::Tensor X_i8,
    torch::Tensor X_scale,
    bool apply_gelu,
    bool use_fwht
) {
    torch::Tensor X = (X_in.scalar_type() == at::kHalf || X_in.scalar_type() == at::kBFloat16)
        ? X_in : X_in.to(at::kBFloat16);
    if (!X.is_contiguous()) X = X.contiguous();
    int M = X.size(0);
    int K = X.size(1);
    int M_pad = X_i8.size(0);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    bool fwht_ok = use_fwht && ((K & 255) == 0) && (K <= 16384);

    if (X.scalar_type() == at::kHalf) {
        launch_quantize_act_16<__half>(reinterpret_cast<const __half*>(X.data_ptr()), X_i8, X_scale, M, M_pad, K, apply_gelu, fwht_ok, stream);
    } else {
        launch_quantize_act_16<__hip_bfloat16>(reinterpret_cast<const __hip_bfloat16*>(X.data_ptr()), X_i8, X_scale, M, M_pad, K, apply_gelu, fwht_ok, stream);
    }
}

void unpack_weight_int8(
    torch::Tensor W_raw,
    torch::Tensor W_i8,
    torch::Tensor W_scale,
    int qtype,
    int N,
    int K,
    float fp8_global_scale,
    bool use_fwht
) {
    int N_pad = W_i8.size(0);
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    bool fwht_ok = use_fwht && ((K & 255) == 0) && (K <= 16384);
    if (fwht_ok) {
        kino_gfx1100::k_unpack_weight_to_int8<true><<<N_pad, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(W_raw.data_ptr()),
            W_i8.data_ptr<int8_t>(), W_scale.data_ptr<float>(), qtype, N, N_pad, K, fp8_global_scale);
    } else {
        kino_gfx1100::k_unpack_weight_to_int8<false><<<N_pad, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(W_raw.data_ptr()),
            W_i8.data_ptr<int8_t>(), W_scale.data_ptr<float>(), qtype, N, N_pad, K, fp8_global_scale);
    }
}

void unpack_ggml_bf16(
    torch::Tensor W_raw,
    torch::Tensor W_out,
    int qtype,
    int N,
    int K,
    float fp8_global_scale
) {
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(N, ((K >> 8) + 7) / 8);
    if (W_out.scalar_type() == at::kHalf) {
        kino_gfx1100::k_unpack_ggml_to_16<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(W_raw.data_ptr()),
            reinterpret_cast<__half*>(W_out.data_ptr()),
            qtype, N, K, fp8_global_scale
        );
    } else {
        kino_gfx1100::k_unpack_ggml_to_16<__hip_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(W_raw.data_ptr()),
            reinterpret_cast<__hip_bfloat16*>(W_out.data_ptr()),
            qtype, N, K, fp8_global_scale
        );
    }
}

void wmma_int8_gemm(
    torch::Tensor A_i8,
    torch::Tensor B_i8,
    torch::Tensor x_scale,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_f32,
    torch::Tensor C_out,
    int M, int N, int K
) {
    int num_pid_m = A_i8.size(0) / 128;
    int num_pid_n = B_i8.size(0) / 256;
    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    const float* b_ptr = (bias_f32.has_value() && bias_f32.value().defined())
        ? bias_f32.value().data_ptr<float>() : nullptr;

    if (C_out.scalar_type() == at::kHalf) {
        kino_gfx1100::k_wmma_int8_gemm_gfx1100<__half><<<num_pid_m * num_pid_n, 256, 0, stream>>>(
            A_i8.data_ptr<int8_t>(), B_i8.data_ptr<int8_t>(),
            x_scale.data_ptr<float>(), w_scale.data_ptr<float>(), b_ptr,
            reinterpret_cast<__half*>(C_out.data_ptr()),
            M, N, K, num_pid_m, num_pid_n
        );
    } else {
        kino_gfx1100::k_wmma_int8_gemm_gfx1100<__hip_bfloat16><<<num_pid_m * num_pid_n, 256, 0, stream>>>(
            A_i8.data_ptr<int8_t>(), B_i8.data_ptr<int8_t>(),
            x_scale.data_ptr<float>(), w_scale.data_ptr<float>(), b_ptr,
            reinterpret_cast<__hip_bfloat16*>(C_out.data_ptr()),
            M, N, K, num_pid_m, num_pid_n
        );
    }
}

struct Sage2StaticWorkspace {
    torch::Tensor i8_pool;
    torch::Tensor f32_pool;

    void clear() {
        i8_pool = torch::Tensor();
        f32_pool = torch::Tensor();
    }
};

static Sage2StaticWorkspace g_sage2_ws;

void free_sage2_workspace() {
    g_sage2_ws.clear();
}

template<typename T>
static void launch_sage2_typed(
    const T* q_ptr, const T* k_ptr, const T* v_ptr, T* out_ptr,
    float* k_mean_ptr, float* v_mean_ptr, float* v_amax_ptr,
    int8_t* q_i8_ptr, float* q_sc_ptr,
    int8_t* k_i8_ptr, float* k_sc_ptr,
    int8_t* vt_i8_ptr, float* v_sc_ptr,
    const int32_t* lut_ptr, int B, int S, int S_pad, int H, int BH, int M_Q128, int topk,
    float sm_scale, hipStream_t stream
) {
    kino_gfx1100::k_kv_mean_amax_blhd<T><<<BH, 256, 0, stream>>>(
        k_ptr, v_ptr, k_mean_ptr, v_mean_ptr, v_amax_ptr, S, H
    );
    dim3 qk_grid((S_pad + 7) / 8, BH);
    kino_gfx1100::k_quantize_qk_blhd_int8<T><<<qk_grid, 256, 0, stream>>>(
        q_ptr, nullptr, q_i8_ptr, q_sc_ptr, B, S, S_pad, H, sm_scale
    );
    kino_gfx1100::k_quantize_qk_blhd_int8<T><<<qk_grid, 256, 0, stream>>>(
        k_ptr, k_mean_ptr, k_i8_ptr, k_sc_ptr, B, S, S_pad, H, 1.0f
    );
    dim3 v_grid((S_pad + 31) / 32, BH);
    kino_gfx1100::k_transpose_quantize_v_blhd<T><<<v_grid, 256, 0, stream>>>(
        v_ptr, v_mean_ptr, v_amax_ptr,
        vt_i8_ptr, v_sc_ptr, S, S_pad, H
    );
    dim3 attn_grid(M_Q128, BH);
    kino_gfx1100::k_sage2_iu8_attn_d128_gfx1100<T><<<attn_grid, 128, 0, stream>>>(
        q_i8_ptr, q_sc_ptr,
        k_i8_ptr, k_sc_ptr,
        vt_i8_ptr, v_sc_ptr, v_mean_ptr,
        lut_ptr, out_ptr, S, S_pad, H, M_Q128, topk
    );
}

torch::Tensor sage2_iu8_attn_blhd(
    torch::Tensor Q_in,     // [B, S, H, 128] fp16 or bf16 (auto-casts fp32 safely!)
    torch::Tensor K_in,
    torch::Tensor V_in,
    c10::optional<torch::Tensor> LUT_opt,
    double sm_scale
) {
    auto orig_dt = Q_in.scalar_type();
    auto work_dt = (orig_dt == at::kHalf || orig_dt == at::kBFloat16) ? orig_dt : at::kBFloat16;
    torch::Tensor Q_blhd = (Q_in.scalar_type() == work_dt) ? Q_in : Q_in.to(work_dt);
    torch::Tensor K_blhd = (K_in.scalar_type() == work_dt) ? K_in : K_in.to(work_dt);
    torch::Tensor V_blhd = (V_in.scalar_type() == work_dt) ? V_in : V_in.to(work_dt);
    if (!Q_blhd.is_contiguous()) Q_blhd = Q_blhd.contiguous();
    if (!K_blhd.is_contiguous()) K_blhd = K_blhd.contiguous();
    if (!V_blhd.is_contiguous()) V_blhd = V_blhd.contiguous();

    int B = Q_blhd.size(0);
    int S = Q_blhd.size(1);
    int H = Q_blhd.size(2);
    int D = Q_blhd.size(3);
    TORCH_CHECK(D == 128, "sage2_iu8_attn_blhd requires head_dim == 128");
    int BH = B * H;
    int S_pad = (S + 63) & ~63;
    int M_BLOCKS = S_pad / 64;

    int64_t need_i8  = 3LL * BH * S_pad * 128;
    int64_t need_f32 = 2LL * BH * S_pad + 4LL * BH * 128;
    if (!g_sage2_ws.i8_pool.defined() || g_sage2_ws.i8_pool.device() != Q_blhd.device() || g_sage2_ws.i8_pool.numel() < need_i8) {
        g_sage2_ws.i8_pool = torch::empty({need_i8}, Q_blhd.options().dtype(torch::kInt8));
    }
    if (!g_sage2_ws.f32_pool.defined() || g_sage2_ws.f32_pool.device() != Q_blhd.device() || g_sage2_ws.f32_pool.numel() < need_f32) {
        g_sage2_ws.f32_pool = torch::empty({need_f32}, Q_blhd.options().dtype(torch::kFloat32));
    }

    int8_t* i8_base   = g_sage2_ws.i8_pool.data_ptr<int8_t>();
    int64_t qk_stride = (int64_t)BH * S_pad * 128;
    int8_t* q_i8_ptr  = i8_base;
    int8_t* k_i8_ptr  = i8_base + qk_stride;
    int8_t* vt_i8_ptr = i8_base + 2 * qk_stride;

    float* f32_base   = g_sage2_ws.f32_pool.data_ptr<float>();
    int64_t sc_stride = (int64_t)BH * S_pad;
    int64_t ch_stride = (int64_t)BH * 128;
    float* q_sc_ptr   = f32_base;
    float* k_sc_ptr   = f32_base + sc_stride;
    float* k_mean_ptr = f32_base + 2 * sc_stride;
    float* v_mean_ptr = k_mean_ptr + ch_stride;
    float* v_amax_ptr = v_mean_ptr + ch_stride;
    float* v_sc_ptr   = v_amax_ptr + ch_stride;

    auto Out = torch::empty_like(Q_blhd);

    const int32_t* lut_ptr = nullptr;
    int topk = M_BLOCKS;
    if (LUT_opt.has_value() && LUT_opt.value().defined()) {
        TORCH_CHECK(LUT_opt.value().size(1) == M_BLOCKS, "LUT dim 1 must equal M_BLOCKS = ceil(S / 64)");
        lut_ptr = LUT_opt.value().data_ptr<int32_t>();
        topk = LUT_opt.value().size(2);
    }

    hipStream_t stream = at::cuda::getCurrentCUDAStream();
    if (work_dt == at::kHalf) {
        launch_sage2_typed<__half>(
            reinterpret_cast<const __half*>(Q_blhd.data_ptr()),
            reinterpret_cast<const __half*>(K_blhd.data_ptr()),
            reinterpret_cast<const __half*>(V_blhd.data_ptr()),
            reinterpret_cast<__half*>(Out.data_ptr()),
            k_mean_ptr, v_mean_ptr, v_amax_ptr,
            q_i8_ptr, q_sc_ptr, k_i8_ptr, k_sc_ptr, vt_i8_ptr, v_sc_ptr,
            lut_ptr, B, S, S_pad, H, BH, M_BLOCKS, topk, (float)sm_scale, stream
        );
    } else {
        launch_sage2_typed<__hip_bfloat16>(
            reinterpret_cast<const __hip_bfloat16*>(Q_blhd.data_ptr()),
            reinterpret_cast<const __hip_bfloat16*>(K_blhd.data_ptr()),
            reinterpret_cast<const __hip_bfloat16*>(V_blhd.data_ptr()),
            reinterpret_cast<__hip_bfloat16*>(Out.data_ptr()),
            k_mean_ptr, v_mean_ptr, v_amax_ptr,
            q_i8_ptr, q_sc_ptr, k_i8_ptr, k_sc_ptr, vt_i8_ptr, v_sc_ptr,
            lut_ptr, B, S, S_pad, H, BH, M_BLOCKS, topk, (float)sm_scale, stream
        );
    }
    return (Out.scalar_type() == orig_dt) ? Out : Out.to(orig_dt);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_act_int8", &quantize_act_int8, "Fused GELU + RHT-256 + Rowwise INT8");
    m.def("unpack_weight_int8", &unpack_weight_int8, "Unpack GGML/FP8/BF16 + RHT-256 -> INT8");
    m.def("unpack_ggml_bf16", &unpack_ggml_bf16, "Fast GGML -> BF16/FP16 Unpack");
    m.def("wmma_int8_gemm", &wmma_int8_gemm, "RDNA3 128x256x32 INT8 WMMA GEMM -> BF16/FP16");
    m.def("sage2_iu8_attn_blhd", &sage2_iu8_attn_blhd, "RDNA3 BM=128 Mixed-Sign iu8_w32 SageAttention-2 BLHD");
    m.def("free_sage2_workspace", &free_sage2_workspace, "Release static Sage2 GPU scratch pool");
}
