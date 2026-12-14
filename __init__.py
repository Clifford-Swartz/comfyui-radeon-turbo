"""
ComfyUI Custom Node Pack: Kino GFX1100 Turbo (RDNA3 RX 7900 XTX Superoptimizer)
"""
from .turbo_engine import STATE, ARENA, install_kino_gfx1100_patches, install_pyramid_cfg_hook, load_gfx1100_ext


class KinoGfx1100TurboPatcher:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "use_w8a8_wmma": ("BOOLEAN", {"default": True}),
                "use_fwht_256": ("BOOLEAN", {"default": True}),
                "high_cfg_bf16_guard": ("BOOLEAN", {"default": True}),
                "use_pyramid_cfg": ("BOOLEAN", {"default": True}),
                "pyramid_cfg_ratio": ("FLOAT", {"default": 0.60, "min": 0.40, "max": 1.00, "step": 0.05}),
                "use_sparse_sage2": ("BOOLEAN", {"default": True}),
                "sparsity_ratio": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 0.90, "step": 0.01}),
                "dense_last_steps": ("INT", {"default": 1, "min": 0, "max": 4}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "kino/rocm_gfx1100"

    def patch(
        self,
        model,
        use_w8a8_wmma,
        use_fwht_256,
        high_cfg_bf16_guard,
        use_pyramid_cfg,
        pyramid_cfg_ratio,
        use_sparse_sage2,
        sparsity_ratio,
        dense_last_steps,
    ):
        install_kino_gfx1100_patches()
        STATE.enabled = True
        STATE.use_w8a8_wmma = use_w8a8_wmma
        STATE.use_fwht = use_fwht_256
        STATE.high_cfg_bf16_guard = high_cfg_bf16_guard
        STATE.use_sparse_sage2 = use_sparse_sage2
        STATE.sparsity_ratio = sparsity_ratio
        STATE.dense_last_steps = dense_last_steps
        STATE.reset_shot()

        m = model.clone()
        if use_pyramid_cfg and pyramid_cfg_ratio < 0.99:
            install_pyramid_cfg_hook(m, ratio=pyramid_cfg_ratio)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "KinoGfx1100TurboPatcher": KinoGfx1100TurboPatcher,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinoGfx1100TurboPatcher": "Kino RDNA3 (gfx1100) WMMA + Sparse Sage2 Turbo",
}
