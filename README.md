# `comfyui-radeon-turbo` — 3.5× `Wan 2.2` & 11.7× `Qwen-Image-Edit` on Radeon RX 7900 XTX

Native **ROCm 7.14 (`LLVM 23`) HIP C++** custom node and HBM-resident session engine for **ComfyUI** on **AMD Radeon RX 7900 XTX (`24 GB`, `gfx1100`)**.

Delivers **`3.46×` faster `Wan 2.2 I2V A14B`** 2-stage video generation (`265.9 s` -> **`76.56 s`** warm, `0.9638` latent cosine, `48.93 dB` Frame-0 PSNR) and **`11.70×` faster `Qwen-Image-Edit-2511 20B`** image editing (`61.3 s` -> **`5.24 s`** warm) on a single 24 GB RDNA3 desktop card.

---

## Verified Benchmarks (`RX 7900 XTX 24 GB` @ `400 W COMPUTE`, ROCm 7.14)

| Workload | Windows Stock | Linux Stock (`GGUF` + `Sage`) | **`comfyui-radeon-turbo` (Warm)** | **`comfyui-radeon-turbo` (Cold)** | **Speedup** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Wan 2.2 I2V A14B` 2-Stage Action Video** (`2 × 14B Q5_K_M` + Act-LoRA + 4-Step Lightning, `832×480×65`, `S = 26,520`) | `~295 s` | `265.86 s` | **`76.56 s`** (`76.89 s` w/ MP4) | **`94.86 s`** (`98.79 s` w/ init) | **`3.46×`** vs. Linux / **`~3.85×`** vs. Win |
| **`Qwen-Image-Edit-2511` 3D Camera Orbit** (`20B Q6_K 17.9 GB` + 4-Step Lightning + `ReferenceLatent`, `896×512`) | `~75 s` | `61.29 s` (`49.46 s` sample) | **`5.24 s`** (`4.95 s` sample, `1.05 it/s` DiT) | `14.1 s` | **`11.70×`** e2e (`10.0×` sample) |

---

## Key Architecture Innovations

1. **Wave32 `128×256×32` `RHT-256` `W8A8` INT8 WMMA GEMM (`csrc/kino_gfx1100.hip`):**
   - Sustains **`93–97 TOPS`** on RDNA3 `v_wmma_i32_16x16x16_iu8` (`1.66×` over ROCm `fp16` rocBLAS).
   - Unpacks GGML `Q3_K` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` blocks directly in LDS/registers into a 1-warp randomized Hadamard transform (`fwht256_warp_f32` + deterministic sign flip) to suppress activation/weight outliers without full-tensor FP16 materialization.
   - Zero-copy `FP16` and `BF16` output traits (`FpTrait<T>`).
2. **Block-Sparse `SageAttention-2` `iu8_w32` (`D = 128`, `BM = 64`, `S = 26,520`):**
   - Native Wave32 `__launch_bounds__(128, 3)` mixed-sign INT8×UINT8 WMMA attention with per-block `local_m` dynamic range (`UINT8 [0..255]` `P`) achieving **`36.71 dB` SNR** against dense FP16 attention while cutting `O(S^2)` self-attention latency by $>2\times$.
3. **Full-`832×480` Temporal-Stride-2 Exact-3D-RoPE CFG (`turbo_engine.py`):**
   - Evaluates Step-0 `uncond` at full `832×480` spatial resolution with exact `scale_t = 2.0` 3D RoPE coordinates (`Step-0 SNR = 38.69 dB`, `cos = 0.999991`), preserving crisp negative-prompt spatial frequencies with zero FOV shift.
   - Pre-fused GPU Sidecar-LoRA (`(x @ down.T) @ up.T * scale`) enables **`0.00 s` live LoRA toggling** across sampling steps (e.g., Step 0 raw motion LoRA -> Steps 1–3 motion + 4-step Lightning LoRA) with zero weight clones.
   - Deterministic `WanT2VCrossAttention` & `WanI2VCrossAttention` K/V step cache + zero-copy `QwenImage.Attention` C++ INT8 hook.
4. **Dual-Head `10.5 GiB` HBM Residency + Pinned PCIe 4.0 Tail Streamer (`kino_session.py`, `fastpan2_session.py`):**
   - Keeps `5.25 GiB × 2` (`HighNoise` + `LowNoise` heads) permanently resident in VRAM and streams the shared tail across a `2 × 128 MB` double-buffered pinned DMA ring (`0.84 s` stage swap, `0` TTM GTT spillover), releasing the tail slab prior to `VAEDecode` so `WanVAE` always runs **100% untiled (`8.9 s`)**.
   - Includes `FastPAN2SplitBlockStreamer` / `FastPAN2Session` for streaming `29B` `FastPAN2` + `Qwen3.5-9B` + 48-channel `Wan2.2 VAE` cleanly inside 24 GB HBM + 32 GB system RAM via `os.pread` + `POSIX_FADV_DONTNEED`.

---

## Installation

Clone directly into your ComfyUI `custom_nodes/` directory ( requires `ComfyUI-GGUF` and PyTorch built for ROCm `gfx1100`):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Clifford-Swartz/comfyui-radeon-turbo.git kino_gfx1100_turbo
```

On first import (or workflow execution using the **`Kino gfx1100 Turbo Patcher`** node), `turbo_engine.py` automatically JIT-compiles `csrc/kino_gfx1100.hip` into `build/kino_gfx1100_ext.so` with `-O3 --offload-arch=gfx1100`.

### Python Resident Session Quickstart (`Wan 2.2 I2V A14B`)

```python
from custom_nodes.kino_gfx1100_turbo.kino_session import KinoTurboSession

sess = KinoTurboSession()  # auto-discovers ComfyUI root
out = sess.generate_i2v(
    image_path="input/keyframe.png",
    prompt="cinematic tracking shot, crisp lighting, fluid motion",
    width=832,
    height=480,
    length=65,
    seed=42,
)
sess.release_vram()  # returns idle GPU VRAM cleanly to ~0.5 GiB
```

## License

Apache-2.0
