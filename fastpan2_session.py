"""
Stage-Isolated, Split-Block HBM Streamer for FastPAN2 (29B MMDiT, Apache-2.0) on RX 7900 XTX 24 GB (gfx1100).

Safety Contract on Pop!_OS Linux + ROCm 7.14 (`amdgpu`):
  1. Never load Qwen3.5-9B text encoder, Wan2.2 48-ch VAE, and FastPAN2 29B simultaneously.
  2. Load `fastpan2_int8_convrot.safetensors` (25.58 GiB) via zero-copy `safetensors` NVMe `mmap`
     (0 bytes anonymous RAM, 0 bytes `zram` pressure).
  3. Keep `N_RESIDENT` blocks (default 24/44 = ~14.5 GiB + ~0.6 GiB headers) resident in HBM, drop their
     OS file page-cache pages via `POSIX_FADV_DONTNEED`, and double-buffer stream blocks `24..43`
     (~11.0 GiB, hot in DDR5 OS page cache) through TWO 640 MiB pinned host slabs (1.25 GiB GTT total)
     into TWO 640 MiB GPU HBM slabs (1.25 GiB HBM total -> ~15.8 GiB total weights in HBM).
  4. Monitor `/sys/class/drm/card1/device/mem_info_{vram,gtt}_used` on every step and abort cleanly
     in Python before `cosmic-comp` Wayland desktop can ever be starved.
  5. Evict all GPU DiT weights via O(1) `hipFree` (0 bytes DtoH copy) BEFORE `wan2.2_vae` decodes.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import dataclasses
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Callable, Optional

import safetensors
import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ldm.common_dit
import comfy.ldm.minimax.sampling
import comfy.ldm.pan2.model as pan2_mod
import comfy.latent_formats
import comfy.model_detection
import comfy.model_management as mm
import comfy.ops
import comfy.sd
import comfy.supported_models
import comfy.utils
import comfy_kitchen as ck
from comfy.quant_ops import QuantizedTensor
from comfy_extras.nodes_wan import Wan22ImageToVideoLatent

VSA2_TILE = (4, 4, 8)
HEAD_DIM = 128


def read_amdgpu_mem_gib(card: str = "card1") -> tuple[float, float]:
    """Return `(vram_used_gib, gtt_used_gib)` directly from Linux `amdgpu` sysfs."""
    base = Path(f"/sys/class/drm/{card}/device")
    if not base.exists():
        for cand in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
            if int(cand.read_text().strip()) > (16 << 30):
                base = cand.parent
                break
    vram = int((base / "mem_info_vram_used").read_text().strip()) / (1024 ** 3)
    gtt = int((base / "mem_info_gtt_used").read_text().strip()) / (1024 ** 3)
    return vram, gtt


def read_sys_mem_avail_gib() -> float:
    """Return Linux `/proc/meminfo` `MemAvailable` in GiB."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 ** 2)
    except Exception:
        pass
    return 30.0


def trim_glibc_heap() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def hard_free_gpu() -> tuple[float, float]:
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()
    trim_glibc_heap()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return read_amdgpu_mem_gib()


class BlockSlabPlan:
    """Contiguous byte-packing manifest for one CPU-resident `JointBlock`."""

    def __init__(self, block: nn.Module):
        self.qt_items: list[tuple[nn.Module, str, object, QuantizedTensor, int, int, list[tuple[str, torch.Tensor, int, int]]]] = []
        self.plain_items: list[tuple[dict, str, object, torch.Tensor, int, int]] = []

        offset = 0

        def align256(x: int) -> int:
            return (x + 255) & ~255

        for mod in block.modules():
            for pname, p in list(mod._parameters.items()):
                if p is None:
                    continue
                if isinstance(p, QuantizedTensor) or isinstance(getattr(p, "data", None), QuantizedTensor):
                    qt: QuantizedTensor = p if isinstance(p, QuantizedTensor) else p.data
                    q_nb = qt._qdata.numel() * qt._qdata.element_size()
                    q_off = offset
                    offset = align256(offset + q_nb)
                    param_tensors: list[tuple[str, torch.Tensor, int, int]] = []
                    for fld in dataclasses.fields(qt._params):
                        val = getattr(qt._params, fld.name)
                        if torch.is_tensor(val):
                            vt = val.detach().contiguous()
                            v_nb = vt.numel() * vt.element_size()
                            v_off = offset
                            offset = align256(offset + v_nb)
                            param_tensors.append((fld.name, vt, v_off, v_nb))
                    self.qt_items.append((mod, pname, p, qt, q_off, q_nb, param_tensors))
                else:
                    t = p.detach()
                    if not t.is_contiguous():
                        t = t.contiguous()
                    nb = t.numel() * t.element_size()
                    t_off = offset
                    offset = align256(offset + nb)
                    self.plain_items.append((mod._parameters, pname, p, t, t_off, nb))

            for bname, b in list(mod._buffers.items()):
                if b is None:
                    continue
                t = b.detach()
                if not t.is_contiguous():
                    t = t.contiguous()
                nb = t.numel() * t.element_size()
                t_off = offset
                offset = align256(offset + nb)
                self.plain_items.append((mod._buffers, bname, b, t, t_off, nb))

        self.total_bytes = max(offset, 256)

    def pack_into_pinned(self, pin_u8: torch.Tensor) -> int:
        for _mod, _pname, _orig, qt, q_off, q_nb, param_tensors in self.qt_items:
            pin_u8[q_off : q_off + q_nb].copy_(qt._qdata.view(torch.uint8).reshape(-1))
            for _fname, vt, v_off, v_nb in param_tensors:
                pin_u8[v_off : v_off + v_nb].copy_(vt.view(torch.uint8).reshape(-1))
        for _dct, _k, _orig, t, t_off, nb in self.plain_items:
            pin_u8[t_off : t_off + nb].copy_(t.view(torch.uint8).reshape(-1))
        return self.total_bytes

    def bind_gpu_slab(self, gpu_u8: torch.Tensor) -> None:
        for mod, pname, _orig, qt, q_off, q_nb, param_tensors in self.qt_items:
            g_q = gpu_u8[q_off : q_off + q_nb].view(qt._qdata.dtype).reshape(qt._qdata.shape)
            rep = {}
            for fname, vt, v_off, v_nb in param_tensors:
                rep[fname] = gpu_u8[v_off : v_off + v_nb].view(vt.dtype).reshape(vt.shape)
            g_params = dataclasses.replace(qt._params, **rep)
            g_qt = QuantizedTensor(g_q, qt._layout_cls, g_params)
            mod._parameters[pname] = g_qt
        for dct, k, _orig, t, t_off, nb in self.plain_items:
            g_t = gpu_u8[t_off : t_off + nb].view(t.dtype).reshape(t.shape)
            if dct is not None:
                dct[k] = g_t

    def unbind_to_cpu(self) -> None:
        for mod, pname, orig, *_ in self.qt_items:
            mod._parameters[pname] = orig
        for dct, k, orig, *_ in self.plain_items:
            dct[k] = orig

    def drop_cpu_backing(self) -> None:
        """Replace 538 MiB of CPU/mmap tensor data with 0-byte `meta` shape/dtype stubs once `pack_file` is on NVMe."""
        new_qt = []
        for mod, pname, _orig, qt, q_off, q_nb, param_tensors in self.qt_items:
            meta_q = torch.empty(qt._qdata.shape, dtype=qt._qdata.dtype, device="meta")
            meta_rep = {}
            new_pt = []
            for fname, vt, v_off, v_nb in param_tensors:
                mv = torch.empty(vt.shape, dtype=vt.dtype, device="meta")
                meta_rep[fname] = mv
                new_pt.append((fname, mv, v_off, v_nb))
            meta_params = dataclasses.replace(qt._params, **meta_rep)
            meta_qt = QuantizedTensor(meta_q, qt._layout_cls, meta_params)
            mod._parameters[pname] = None
            new_qt.append((mod, pname, None, meta_qt, q_off, q_nb, new_pt))
        self.qt_items = new_qt

        new_plain = []
        for dct, k, _orig, t, t_off, nb in self.plain_items:
            mt = torch.empty(t.shape, dtype=t.dtype, device="meta")
            dct[k] = None
            new_plain.append((dct, k, None, mt, t_off, nb))
        self.plain_items = new_plain


class SidecarLoRAHooks:
    """
    Zero-dequantization Sidecar LoRA manager for `int8_convrot` `PAN2` blocks.
    Keeps `Linear.weight_function` empty so `comfy_kitchen` runs full-speed INT8 ConvRot GEMM,
    and adds `(x @ A.T) @ (scale * B.T)` in BF16 on active steps only!
    """

    def __init__(self):
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.active: bool = True
        self.step_scale: float = 1.0

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def attach(
        self,
        pan2_model: pan2_mod.PAN2,
        lora_sd: dict[str, torch.Tensor],
        strength: float = 1.0,
        device: torch.device = torch.device("cuda:0"),
    ) -> int:
        self.clear()
        # Accept keys like:
        #   diffusion_model.transformer_blocks.{i}.attn.{port}.lora_down.weight (or lora_A.weight)
        pairs: dict[str, dict[str, torch.Tensor]] = {}
        for k, v in lora_sd.items():
            clean = k
            for pref in ("diffusion_model.", "transformer.", "model."):
                if clean.startswith(pref):
                    clean = clean[len(pref):]
            for suf, kind in (
                (".lora_down.weight", "down"),
                (".lora_A.weight", "down"),
                (".lora_up.weight", "up"),
                (".lora_B.weight", "up"),
                (".alpha", "alpha"),
            ):
                if clean.endswith(suf):
                    mod_path = clean[: -len(suf)]
                    pairs.setdefault(mod_path, {})[kind] = v
                    break

        named_mods = dict(pan2_model.named_modules())
        attached = 0
        for mod_path, d in pairs.items():
            if "down" not in d or "up" not in d:
                continue
            target = named_mods.get(mod_path)
            if target is None:
                continue
            A = d["down"].to(device=device, dtype=torch.bfloat16).contiguous()
            B = d["up"].to(device=device, dtype=torch.bfloat16).contiguous()
            rank = A.shape[0]
            alpha = float(d["alpha"].item()) if "alpha" in d else float(rank)
            base_scale = float(strength) * (alpha / max(rank, 1))
            A_t = A.t().contiguous()
            B_t_scaled = (B * base_scale).t().contiguous()

            def _make_hook(a_t: torch.Tensor, b_t: torch.Tensor):
                def _hook(_module, inputs, output):
                    if not self.active or self.step_scale == 0.0:
                        return output
                    x = inputs[0]
                    if x.dtype != torch.bfloat16:
                        x_bf = x.to(torch.bfloat16)
                    else:
                        x_bf = x
                    delta = (x_bf @ a_t) @ b_t
                    if self.step_scale != 1.0:
                        delta = delta * self.step_scale
                    return output + delta.to(output.dtype)

                return _hook

            self.handles.append(target.register_forward_hook(_make_hook(A_t, B_t_scaled)))
            attached += 1
        return attached


class FastPAN2SplitBlockStreamer:
    """
    Loads `fastpan2_int8_convrot.safetensors` via zero-copy `mmap`, keeps `n_resident` blocks in HBM,
    and double-buffer streams the remaining blocks via two pinned DMA slabs (< 19.0 GiB HBM, < 1.5 GiB GTT).
    """

    def __init__(
        self,
        ckpt_path: Optional[str] = None,
        n_resident: int = 16,
        vsa_keep_percent: float = 10.0,
        max_vram_gib: float = 19.5,
        max_gtt_gib: float = 2.8,
        min_ram_avail_gib: float = 7.0,
        device: str = "cuda:0",
    ):
        default_comfy = Path(__file__).resolve().parents[2]
        self.ckpt_path = ckpt_path or str(default_comfy / "models/diffusion_models/fastpan2_int8_convrot.safetensors")
        self.n_resident = n_resident
        self.vsa_topk_ratio = vsa_keep_percent / 100.0
        self.max_vram_gib = max_vram_gib
        self.max_gtt_gib = max_gtt_gib
        self.min_ram_avail_gib = min_ram_avail_gib
        self.device = torch.device(device)

        self._safe_handle = None
        self._pack_fd: Optional[int] = None
        self._pack_path: Optional[Path] = None
        self._pack_slices: dict[int, tuple[int, int]] = {}
        self.model: Optional[pan2_mod.PAN2] = None
        self.model_config = None
        self.model_sampling = None
        self.latent_format = comfy.latent_formats.Wan22()
        self.plans: dict[int, BlockSlabPlan] = {}
        self.pin_bufs: Optional[list[torch.Tensor]] = None
        self.gpu_bufs: Optional[list[torch.Tensor]] = None
        self.copy_stream: Optional[torch.cuda.Stream] = None
        self.copy_events: Optional[list[torch.cuda.Event]] = None
        self.compute_events: Optional[list[torch.cuda.Event]] = None
        self.pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self.sidecar_lora = SidecarLoRAHooks()

    def check_safety(self, where: str = "") -> tuple[float, float]:
        v_gib, g_gib = read_amdgpu_mem_gib()
        ram_avail = read_sys_mem_avail_gib()
        if ram_avail < self.min_ram_avail_gib + 2.0:
            trim_glibc_heap()
            if self._pack_fd is not None and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(self._pack_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            ram_avail = read_sys_mem_avail_gib()
        if v_gib > self.max_vram_gib or g_gib > self.max_gtt_gib or ram_avail < self.min_ram_avail_gib:
            self.unload()
            raise RuntimeError(
                f"[AMD GTT/VRAM/RAM GUARD ABORT @ {where}] VRAM={v_gib:.2f} GiB (max {self.max_vram_gib:.2f}), "
                f"GTT={g_gib:.2f} GiB (max {self.max_gtt_gib:.2f}), MemAvail={ram_avail:.2f} GiB (min {self.min_ram_avail_gib:.2f})."
            )
        return v_gib, g_gib

    def load(self) -> dict:
        if self.model is not None:
            return {"already_loaded": True}
        t0 = time.time()
        hard_free_gpu()

        f = safetensors.safe_open(self.ckpt_path, framework="pt", device="cpu")
        self._safe_handle = f
        metadata = f.metadata() or {}
        all_keys = list(f.keys())

        # Detect key prefix (e.g. "" or "model.diffusion_model.")
        key_prefix = ""
        for cand in ("", "model.diffusion_model.", "diffusion_model.", "transformer."):
            if f"{cand}x_embedder.weight" in all_keys:
                key_prefix = cand
                break

        # Build light header dict with dummy shape views ONLY for detect_unet_config (no 25 GB dict allocation!)
        probe_keys = [
            f"{key_prefix}transformer_blocks.0.scale_shift_table_context",
            f"{key_prefix}transformer_blocks.0.ff.net.0.proj.weight",
            f"{key_prefix}transformer_blocks.0.ff_context.net.0.proj.weight",
            f"{key_prefix}x_embedder.weight",
            f"{key_prefix}adaln_t_table",
            f"{key_prefix}transformer_blocks.0.attn.to_gate_compress.weight",
        ]
        probe_sd = {}
        for k in all_keys:
            if k in probe_keys:
                probe_sd[k] = f.get_tensor(k)
            elif k.startswith(f"{key_prefix}transformer_blocks.") and k.endswith(".scale_shift_table_context"):
                probe_sd[k] = torch.empty(1)

        unet_cfg = comfy.model_detection.detect_unet_config(probe_sd, key_prefix, metadata=metadata)
        del probe_sd

        self.model_config = comfy.supported_models.PAN2(unet_cfg)
        if "pdd_sigmas" in unet_cfg:
            self.model_sampling = comfy.ldm.minimax.sampling.MiniMaxH3ImageModelSampling(self.model_config)
        else:
            self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow(shift=9.0, multiplier=1.0)

        ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
        pan2 = pan2_mod.PAN2(**unet_cfg, dtype=torch.bfloat16, device="cpu", operations=ops)
        pan2.eval()

        # Group keys by top-level component so we never materialize a 25 GB Python dict at once!
        non_block_sd = {}
        block_keys: dict[int, list[str]] = {i: [] for i in range(len(pan2.transformer_blocks))}
        plen = len(key_prefix)
        for k in all_keys:
            if not k.startswith(key_prefix):
                continue
            rk = k[plen:]
            if rk.startswith("transformer_blocks."):
                parts = rk.split(".", 2)
                b_idx = int(parts[1])
                block_keys[b_idx].append(k)
            else:
                non_block_sd[rk] = f.get_tensor(k)

        # Load non-block headers cleanly without walking transformer_blocks.* before per-block load!
        for sub_name in ("x_embedder", "time_embedder", "context_embedder", "context_refiner", "norm_out", "proj_out"):
            sub_mod = getattr(pan2, sub_name, None)
            if sub_mod is not None:
                sub_pref = f"{sub_name}."
                sub_sd = {rk[len(sub_pref):]: v for rk, v in non_block_sd.items() if rk.startswith(sub_pref)}
                sub_mod.load_state_dict(sub_sd, strict=True)
        if pan2.use_adaln_curves and "adaln_t_table" in non_block_sd:
            pan2.adaln_t_table = non_block_sd["adaln_t_table"].to(dtype=torch.float32)
        if "context_type_embedding" in non_block_sd:
            pan2.context_type_embedding = nn.Parameter(non_block_sd["context_type_embedding"], requires_grad=False)
        del non_block_sd

        # Move non-block headers directly to GPU (~0.6 GiB)
        pan2.x_embedder.to(self.device)
        if pan2.use_adaln_curves:
            pan2.adaln_t_table = pan2.adaln_t_table.to(self.device)
        else:
            pan2.time_embedder.to(self.device)
        pan2.context_embedder.to(self.device)
        pan2.context_refiner.to(self.device)
        pan2.context_type_embedding = nn.Parameter(pan2.context_type_embedding.to(self.device), requires_grad=False)
        pan2.norm_out.to(self.device)
        pan2.proj_out.to(self.device)

        max_stream_bytes = 0
        n_blocks = len(pan2.transformer_blocks)
        n_res = min(self.n_resident, n_blocks)

        for b_idx in range(n_blocks):
            b_prefix = f"{key_prefix}transformer_blocks.{b_idx}."
            b_plen = len(b_prefix)
            bsd = {k[b_plen:]: f.get_tensor(k) for k in block_keys[b_idx]}
            blk = pan2.transformer_blocks[b_idx]
            blk.load_state_dict(bsd, strict=True)
            del bsd
            if b_idx < n_res:
                blk.to(self.device)
            else:
                plan = BlockSlabPlan(blk)
                self.plans[b_idx] = plan
                if plan.total_bytes > max_stream_bytes:
                    max_stream_bytes = plan.total_bytes

        # Pre-pack streamed blocks once onto NVMe, DROP all safetensors mmap references (releasing 25.6 GiB!),
        # and stream via direct `os.pread` + `POSIX_FADV_DONTNEED` so OS page-cache usage stays < 0.6 GiB (leaving >20 GiB RAM free!).
        self._pack_slices.clear()
        if self._pack_fd is not None:
            try:
                os.close(self._pack_fd)
            except Exception:
                pass
            self._pack_fd = None
        if max_stream_bytes > 0:
            default_comfy = Path(__file__).resolve().parents[2]
            pack_dir = default_comfy / "output/kino/exp23_pan2_platos_key/mmap_cache"
            pack_dir.mkdir(parents=True, exist_ok=True)
            ckpt_mtime = int(os.path.getmtime(self.ckpt_path))
            pack_file = pack_dir / f"fastpan2_stream_res{n_res}_{ckpt_mtime}.bin"
            self._pack_path = pack_file
            total_pack_bytes = sum(((self.plans[b].total_bytes + 4095) & ~4095) for b in range(n_res, n_blocks))

            need_build = (not pack_file.exists()) or (pack_file.stat().st_size != total_pack_bytes)
            tmp_buf = torch.empty((max_stream_bytes,), dtype=torch.uint8) if need_build else None
            with open(pack_file, "r+b" if pack_file.exists() and not need_build else "wb") as pf:
                cur_off = 0
                for b_idx in range(n_res, n_blocks):
                    nb = self.plans[b_idx].total_bytes
                    if need_build:
                        pf.seek(cur_off)
                        self.plans[b_idx].pack_into_pinned(tmp_buf[:nb])
                        pf.write(memoryview(tmp_buf[:nb].numpy()))
                    # Release safetensors mmap tensor references on streamed blocks so `f` truly closes & unmaps!
                    self.plans[b_idx].drop_cpu_backing()
                    self._pack_slices[b_idx] = (cur_off, nb)
                    cur_off += (nb + 4095) & ~4095
                if need_build:
                    pf.truncate(total_pack_bytes)
                    pf.flush()
                    os.fsync(pf.fileno())
            del tmp_buf
            self._pack_fd = os.open(str(pack_file), os.O_RDONLY)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(self._pack_fd, 0, total_pack_bytes, os.POSIX_FADV_DONTNEED)

        self._safe_handle = None
        del f
        gc.collect()
        trim_glibc_heap()
        try:
            fd = os.open(self.ckpt_path, os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, 0, os.fstat(fd).st_size, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except Exception:
            pass

        if max_stream_bytes > 0:
            slab_sz = ((max_stream_bytes + (4 << 20) - 1) // (4 << 20)) * (4 << 20)
            self.pin_bufs = [
                torch.empty((slab_sz,), dtype=torch.uint8, pin_memory=True),
                torch.empty((slab_sz,), dtype=torch.uint8, pin_memory=True),
            ]
            self.gpu_bufs = [
                torch.empty((slab_sz,), dtype=torch.uint8, device=self.device),
                torch.empty((slab_sz,), dtype=torch.uint8, device=self.device),
            ]
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.pin_free_events = [torch.cuda.Event(), torch.cuda.Event()]
            self.copy_events = [torch.cuda.Event(), torch.cuda.Event()]
            self.compute_events = [torch.cuda.Event(), torch.cuda.Event()]
            cur_s = torch.cuda.current_stream(self.device)
            for ev in self.pin_free_events:
                ev.record(cur_s)
            for ev in self.compute_events:
                ev.record(cur_s)
            self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

        self.model = pan2
        torch.cuda.synchronize()
        v_gib, g_gib = self.check_safety("post_load")
        return {
            "load_sec": round(time.time() - t0, 2),
            "num_layers": n_blocks,
            "n_resident": n_res,
            "n_streamed": n_blocks - n_res,
            "stream_slab_mib": round(max_stream_bytes / (1024 ** 2), 1),
            "vram_gib": round(v_gib, 2),
            "gtt_gib": round(g_gib, 2),
        }

    def unload(self) -> tuple[float, float]:
        self.sidecar_lora.clear()
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        if self.model is not None:
            for b_idx, plan in self.plans.items():
                try:
                    plan.unbind_to_cpu()
                except Exception:
                    pass
        self.plans.clear()
        self.gpu_bufs = None
        self.pin_bufs = None
        self.copy_stream = None
        self.pin_free_events = None
        self.copy_events = None
        self.compute_events = None
        self.model = None
        self._pack_slices.clear()
        if self._pack_fd is not None:
            try:
                os.close(self._pack_fd)
            except Exception:
                pass
            self._pack_fd = None
        self._safe_handle = None
        return hard_free_gpu()

    def _vsa2_attention_for_block(
        self,
        block: pan2_mod.JointBlock,
        img: torch.Tensor,
        txt: torch.Tensor,
        pe: torch.Tensor,
        grid_sizes: tuple[int, int, int],
        transformer_options: dict,
    ) -> torch.Tensor:
        attn = block.attn
        B, n, _ = img.shape
        text_len = txt.shape[1]
        t, h, w = grid_sizes
        n_tokens = n + text_len
        if (
            self.vsa_topk_ratio >= 0.999
            or n_tokens < 4096
            or attn.to_gate_compress is None
            or not ck.vsa2_attn_is_available(img.device)
        ):
            return block.attention(img, txt, pe, transformer_options)

        q, k, v = attn.qkv(img, txt, pe)
        gate = attn.to_gate_compress(img).view(B, n, attn.heads, HEAD_DIM)
        video = torch.arange(n, dtype=torch.int32, device=q.device).view(t, h, w).flip(0).flatten() + text_len
        order = torch.cat([video, torch.arange(text_len, dtype=torch.int32, device=q.device)])
        tiles = math.prod(-(-g // c) for g, c in zip((t, h, w), VSA2_TILE))
        topk = max(1, min(math.ceil(self.vsa_topk_ratio * tiles), tiles))
        out = ck.vsa2_attn(q, k, v.view(B, -1, attn.heads, HEAD_DIM), gate, [t, h, w], text_len, topk, token_order=order)
        return out.flatten(2)

    @torch.no_grad()
    def forward_single_step(
        self,
        x_in: torch.Tensor,
        sigma_val: float,
        context: torch.Tensor,
        sample_sigmas: torch.Tensor,
        step_idx: int = 0,
        capture_layers: Optional[set[int]] = None,
        captured_out: Optional[dict[int, torch.Tensor]] = None,
        plato_steer_fn: Optional[Callable[[int, int, float, torch.Tensor, tuple[int, int, int]], Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        assert self.model is not None
        pan2 = self.model
        B, _, T, H, W = x_in.shape
        dtype, device = torch.bfloat16, self.device
        x = comfy.ldm.common_dit.pad_to_patch_size(x_in.to(device=device, dtype=dtype), pan2.patch_size)
        t, h, w = (s // p for s, p in zip(x.shape[2:], pan2.patch_size))
        grid_sizes = (t, h, w)

        img = pan2.x_embedder(x).flatten(2).transpose(1, 2).contiguous()
        del x

        t_tensor = torch.tensor([sigma_val], device=device, dtype=torch.float32)
        vec = pan2.time_embedding(t_tensor, dtype)
        pe = pan2.rope(t, h, w, device)

        txt = pan2.context_embedder(context.to(device=device, dtype=dtype))
        t_opts = {"sample_sigmas": sample_sigmas.to(device=device), "grid_sizes": grid_sizes}
        for rblk in pan2.context_refiner:
            txt = rblk(txt, t_opts)
        txt = txt + comfy.ops.cast_to_input(pan2.context_type_embedding, txt)

        n_blocks = len(pan2.transformer_blocks)
        n_res = min(self.n_resident, n_blocks)
        main_stream = torch.cuda.current_stream(device)

        def _prefetch_job(b_target: int, slot: int):
            self.pin_free_events[slot].synchronize()
            if b_target in self._pack_slices and self._pack_fd is not None:
                p_off, nb = self._pack_slices[b_target]
                mv = memoryview(self.pin_bufs[slot][:nb].numpy())
                read_tot = 0
                while read_tot < nb:
                    chunk = os.preadv(self._pack_fd, [mv[read_tot:]], p_off + read_tot)
                    if chunk <= 0:
                        raise RuntimeError(f"Short preadv on block {b_target}: {read_tot}/{nb}")
                    read_tot += chunk
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(self._pack_fd, p_off, nb, os.POSIX_FADV_DONTNEED)
            else:
                nb = self.plans[b_target].pack_into_pinned(self.pin_bufs[slot])
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.compute_events[slot])
                self.gpu_bufs[slot][:nb].copy_(self.pin_bufs[slot][:nb], non_blocking=True)
                self.pin_free_events[slot].record(self.copy_stream)
                self.copy_events[slot].record(self.copy_stream)

        pending_fut: Optional[concurrent.futures.Future] = None
        if n_res < n_blocks:
            # Launch prefetch of first streamed block BEFORE resident blocks finish so it's 100% ready at b == n_res!
            pending_fut = self.pool.submit(_prefetch_job, n_res, 0)

        for i in range(n_blocks):
            blk = pan2.transformer_blocks[i]
            streamed = i >= n_res
            slot = (i - n_res) & 1

            if streamed:
                if pending_fut is not None:
                    pending_fut.result()
                    pending_fut = None
                main_stream.wait_event(self.copy_events[slot])
                self.plans[i].bind_gpu_slab(self.gpu_bufs[slot])
                if i + 1 < n_blocks:
                    pending_fut = self.pool.submit(_prefetch_job, i + 1, slot ^ 1)

            def _attn_fn(img_norm, txt_norm, pe_arg, topts_arg):
                return self._vsa2_attention_for_block(blk, img_norm, txt_norm, pe_arg, grid_sizes, topts_arg)

            if capture_layers and i in capture_layers:
                img_prev = img.clone()
                img, txt = blk(img, txt, vec, pe, t_opts, attention=_attn_fn)
                if captured_out is not None:
                    captured_out[i] = (img - img_prev).detach().to("cpu", dtype=torch.float16)
                del img_prev
            else:
                img, txt = blk(img, txt, vec, pe, t_opts, attention=_attn_fn)

            if plato_steer_fn is not None:
                delta = plato_steer_fn(step_idx, i, sigma_val, img, grid_sizes)
                if delta is not None:
                    img = img + delta.to(device=img.device, dtype=img.dtype)

            if streamed:
                self.compute_events[slot].record(main_stream)
                self.plans[i].unbind_to_cpu()

        img = pan2.norm_out(img, vec)
        if pan2.pdd_sigmas is None:
            img = pan2.proj_out(img)
        else:
            img = pan2_mod.pdd_proj_out(pan2.proj_out, img, pan2.pdd_sigmas, float(sigma_val), sample_sigmas.to(device))
        pt, ph, pw = pan2.patch_size
        img = (
            img.view(B, t, h, w, pan2.out_channels, pt, ph, pw)
            .permute(0, 4, 1, 5, 2, 6, 3, 7)
            .reshape(B, pan2.out_channels, t * pt, h * ph, w * pw)
        )
        return img[:, :, :T, :H, :W].float()

    @torch.no_grad()
    def sample_euler_cfg1(
        self,
        latent_image: torch.Tensor,
        noise_mask: Optional[torch.Tensor],
        context: torch.Tensor,
        seed: int = 42,
        steps: int = 8,
        start_step: int = 0,
        init_noisy_latent: Optional[torch.Tensor] = None,
        lora_active_steps: Optional[set[int]] = None,
        plato_steer_fn: Optional[Callable] = None,
        verbose: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """
        Exact ComfyUI CONST/Flow Euler CFG=1.0 sampler over FastPAN2's PDD 32-interval sigma schedule.
          - Supports standard I2V (`start_step=0`, frame 0 pinned via `noise_mask`)
          - Supports Bridge 1 Shared-WanVAE Coarse-to-Fine handoff (`start_step=k`, `init_noisy_latent` supplied!)
          - Supports step-gated Sidecar LoRA (`lora_active_steps={0,1,2}`) and live `plato_steer_fn`!
        """
        assert self.model is not None and self.model_sampling is not None
        device = self.device

        # Build exact ComfyUI `simple` scheduler sigmas on `MiniMaxH3ImageModelSampling` (or DiscreteFlow)
        ms = self.model_sampling
        total_sigmas = len(ms.sigmas)
        sigs = [1.0]
        # ComfyUI `simple_scheduler` indices:
        ss = total_sigmas / float(steps)
        for x in range(steps):
            idx = total_sigmas - 1 - int(x * ss)
            sigs.append(float(ms.sigmas[idx]))
        sigs[-1] = 0.0
        # Wait: ComfyUI simple_scheduler starts at sigmas[-1] (which for PDD is grid[-1] = 1.0 or 0.999)!
        # Let us call comfy.samplers.calculate_sigmas directly so it is bit-for-bit identical to KSampler!
        import comfy.samplers
        sigmas = comfy.samplers.calculate_sigmas(ms, "simple", steps).to(device=device, dtype=torch.float32)

        # Normalize latent_image with Wan22 latent_format.process_in (just like BaseModel.sample!)
        lat_clean = self.latent_format.process_in(latent_image.to(device=device, dtype=torch.float32))
        if noise_mask is not None:
            denoise_mask = noise_mask.to(device=device, dtype=torch.float32)
            known = 1.0 - denoise_mask[:, :1]
            concat_cond = torch.cat((lat_clean * known, known), dim=1)
        else:
            denoise_mask = None
            concat_cond = lat_clean.new_zeros((lat_clean.shape[0], lat_clean.shape[1] + 1) + lat_clean.shape[2:])

        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn(lat_clean.shape, generator=gen, dtype=torch.float32).to(device)

        sigma_0 = float(sigmas[start_step])
        if init_noisy_latent is not None:
            # `init_noisy_latent` is an un-processed Wan22 VAE latent x_clean_approx -> mix to exact flow state at sigma_0!
            lat_ref = self.latent_format.process_in(init_noisy_latent.to(device=device, dtype=torch.float32))
            x = sigma_0 * noise + (1.0 - sigma_0) * lat_ref
        else:
            x = sigma_0 * noise + (1.0 - sigma_0) * lat_clean

        if denoise_mask is not None:
            x = x * denoise_mask + lat_clean * (1.0 - denoise_mask)

        step_times = []
        peak_vram = 0.0
        peak_gtt = 0.0

        for s_idx in range(start_step, steps):
            t_s = time.time()
            sig_cur = float(sigmas[s_idx])
            sig_nxt = float(sigmas[s_idx + 1])

            if lora_active_steps is not None:
                self.sidecar_lora.active = s_idx in lora_active_steps
            else:
                self.sidecar_lora.active = True

            # CONST model_sampling: calculate_input(sigma, x) == x, timestep(sigma) == sigma (since multiplier=1.0)
            t_val = float(ms.timestep(torch.tensor([sig_cur], device=device))[0])
            model_in = torch.cat((x, concat_cond), dim=1)

            raw_out = self.forward_single_step(
                model_in,
                sigma_val=t_val,
                context=context,
                sample_sigmas=sigmas,
                step_idx=s_idx,
                plato_steer_fn=plato_steer_fn,
            )
            # CONST.calculate_denoised(sigma, model_output, model_input) -> x - model_output * sigma
            denoised = x - raw_out * sig_cur
            if denoise_mask is not None:
                denoised = denoised * denoise_mask + lat_clean * (1.0 - denoise_mask)

            # Euler step: d = (x - denoised) / sig_cur == raw_out (on unmasked regions); x_next = x + d * (sig_nxt - sig_cur)
            d = (x - denoised) / max(sig_cur, 1e-6)
            x = x + d * (sig_nxt - sig_cur)
            if denoise_mask is not None and sig_nxt == 0.0:
                x = x * denoise_mask + lat_clean * (1.0 - denoise_mask)

            torch.cuda.synchronize()
            dt = time.time() - t_s
            v_gib, g_gib = self.check_safety(f"step_{s_idx}")
            peak_vram = max(peak_vram, v_gib)
            peak_gtt = max(peak_gtt, g_gib)
            step_times.append(round(dt, 3))
            if verbose:
                print(
                    f"  [FastPAN2 step {s_idx+1}/{steps}] sigma {sig_cur:.4f}->{sig_nxt:.4f} | "
                    f"{dt:.2f}s | VRAM={v_gib:.2f} GiB GTT={g_gib:.2f} GiB",
                    flush=True,
                )

        out_latent = self.latent_format.process_out(x).detach().cpu()
        return out_latent, {
            "sigmas": [round(float(s), 5) for s in sigmas.cpu().tolist()],
            "step_times_sec": step_times,
            "total_sample_sec": round(sum(step_times), 2),
            "peak_vram_gib": round(peak_vram, 2),
            "peak_gtt_gib": round(peak_gtt, 2),
        }


class FastPAN2Session:
    """
    4-Stage HBM-Isolated Orchestrator for FastPAN2 (Qwen3.5-9B -> Wan2.2 VAE Encode -> Split-Block DiT -> Wan2.2 VAE Decode).
    """

    def __init__(
        self,
        comfy_dir: Optional[str] = None,
        n_resident: int = 18,
        vsa_keep_percent: float = 10.0,
        cache_dir: Optional[str] = None,
    ):
        self.comfy_dir = Path(comfy_dir) if comfy_dir else Path(__file__).resolve().parents[2]
        self.te_path = str(self.comfy_dir / "models/text_encoders/qwen3.5_9b_int8_convrot.safetensors")
        self.vae_path = str(self.comfy_dir / "models/vae/wan2.2_vae.safetensors")
        self.dit_path = str(self.comfy_dir / "models/diffusion_models/fastpan2_int8_convrot.safetensors")
        self.cache_dir = Path(cache_dir) if cache_dir else (self.comfy_dir / "output/kino/exp23_pan2_platos_key/te_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.streamer = FastPAN2SplitBlockStreamer(
            ckpt_path=self.dit_path,
            n_resident=n_resident,
            vsa_keep_percent=vsa_keep_percent,
        )

    def encode_captions(self, captions: dict[str, str]) -> dict[str, torch.Tensor]:
        """Encode `{tag: json_or_text_caption}` with `Qwen3.5-9B (pan2)` and cache on NVMe so TE never collides with DiT."""
        results: dict[str, torch.Tensor] = {}
        missing: dict[str, tuple[str, Path]] = {}
        for tag, cap in captions.items():
            h = hashlib.sha256(cap.encode("utf-8")).hexdigest()[:20]
            cp = self.cache_dir / f"pan2_te_{h}.pt"
            if cp.exists():
                results[tag] = torch.load(cp, map_location="cpu", weights_only=True)
            else:
                missing[tag] = (cap, cp)

        if missing:
            self.streamer.unload()
            t0 = time.time()
            clip = comfy.sd.load_clip([self.te_path], clip_type=comfy.sd.CLIPType.PAN2)
            for tag, (cap, cp) in missing.items():
                toks = clip.tokenize(cap)
                cond = clip.encode_from_tokens_scheduled(toks)
                emb = cond[0][0].detach().cpu()
                torch.save(emb, cp)
                results[tag] = emb
            del clip
            v_gib, g_gib = hard_free_gpu()
            print(f"[Stage 1 TE] Encoded {len(missing)} captions in {time.time()-t0:.2f}s -> freed GPU (VRAM={v_gib:.2f} GiB)", flush=True)
        return results

    def encode_i2v(
        self,
        start_img_bhwc: torch.Tensor,
        width: int = 704,
        height: int = 1248,
        length: int = 121,
        full_video_bhwc: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode start frame (and optional full video for Bridge 1 / Plato's Key) with `wan2.2_vae` (48-ch), then free VAE."""
        self.streamer.unload()
        t0 = time.time()
        vae_sd = comfy.utils.load_torch_file(self.vae_path)
        vae = comfy.sd.VAE(sd=vae_sd)
        del vae_sd

        out = Wan22ImageToVideoLatent.execute(
            vae=vae, width=width, height=height, length=length, batch_size=1, start_image=start_img_bhwc
        )[0]
        samples = out["samples"].detach().cpu()
        noise_mask = out["noise_mask"].detach().cpu()

        full_lat = None
        if full_video_bhwc is not None:
            vid_resized = comfy.utils.common_upscale(
                full_video_bhwc.movedim(-1, 1), width, height, "bilinear", "center"
            ).movedim(1, -1)
            full_lat = vae.encode(vid_resized[:, :, :, :3]).detach().cpu()

        del vae
        v_gib, g_gib = hard_free_gpu()
        print(f"[Stage 2 VAE-Enc] Encoded {width}x{height}x{length} -> {tuple(samples.shape)} in {time.time()-t0:.2f}s (VRAM={v_gib:.2f} GiB)", flush=True)
        return samples, noise_mask, full_lat

    def decode_video(self, samples_cpu: torch.Tensor) -> torch.Tensor:
        """Evict DiT first (`O(1)` hipFree), then decode 48-ch `wan2.2_vae` latents to `[F, H, W, 3]` float32 `[0..1]`."""
        self.streamer.unload()
        t0 = time.time()
        vae_sd = comfy.utils.load_torch_file(self.vae_path)
        vae = comfy.sd.VAE(sd=vae_sd)
        del vae_sd
        images = vae.decode(samples_cpu)
        if images.ndim == 5:
            images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
        images = images.clamp(0.0, 1.0).detach().cpu()
        del vae
        v_gib, g_gib = hard_free_gpu()
        print(f"[Stage 4 VAE-Dec] Decoded {tuple(images.shape)} in {time.time()-t0:.2f}s (idle VRAM={v_gib:.2f} GiB, GTT={g_gib:.2f} GiB)", flush=True)
        return images
