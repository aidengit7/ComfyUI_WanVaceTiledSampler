"""
WanVace Tiled Sampler
─────────────────────────────────────────────────────────────────────────────
Tiled i2i sampling for Wan 2.1 Vace video generation in ComfyUI.

Works entirely in latent space — no per-tile VAE encode/decode — which avoids
shape mismatches from Wan's 3D VAE temporal compression.

Workflow:
    [WanVaceToVideo]
        ├─ positive ──► [WanVaceTiledSampler] ──latent──► [VAE Decode]
        ├─ negative ──►          ▲
        └─ latent   ──►          │
    [Wan Model] ─────────────────┘

Tile sizes are specified in pixel units (÷8 internally for latent space).
All frames in the video latent are kept intact per tile — only H and W are tiled.
"""

import math
import logging
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
from tqdm import tqdm

import comfy
from nodes import common_ksampler

logger = logging.getLogger(__name__)

MAX_RESOLUTION = 8192

MODES = {
    "Linear": 0,
    "Chess":  1,
    "None":   2,
}

SEAM_FIX_MODES = {
    "None":                      0,
    "Band Pass":                 1,
    "Half Tile":                 2,
    "Half Tile + Intersections": 3,
}

# Latent compression factor for Wan (spatial only — 8× like all LDMs)
LATENT_SCALE = 8


# ─────────────────────────────────────────────────────────────────────────────
# Sampling helper
# ─────────────────────────────────────────────────────────────────────────────

def _do_sample(
    model, seed: int, steps: int, cfg: float,
    sampler_name: str, scheduler: str,
    positive, negative,
    latent_dict: dict,
    denoise: float,
    custom_sampler=None,
    custom_sigmas=None,
) -> dict:
    if custom_sampler is not None and custom_sigmas is not None:
        try:
            from comfy_extras.nodes_custom_sampler import SamplerCustom
            kwargs = dict(
                model=model, add_noise=True, noise_seed=seed, cfg=cfg,
                positive=positive, negative=negative,
                sampler=custom_sampler, sigmas=custom_sigmas,
                latent_image=latent_dict,
            )
            if hasattr(SamplerCustom, "execute"):
                samples, _ = SamplerCustom.execute(**kwargs)
            else:
                sc = SamplerCustom()
                samples, _ = getattr(sc, sc.FUNCTION)(**kwargs)
            return samples
        except ImportError:
            logger.warning("SamplerCustom not available — falling back to common_ksampler.")

    (samples,) = common_ksampler(
        model, seed, steps, cfg, sampler_name, scheduler,
        positive, negative, latent_dict, denoise=denoise,
    )
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Latent-space mask builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_latent_mask(
    H: int, W: int,
    tile_y1: int, tile_x1: int,
    tile_y2: int, tile_x2: int,
    blur_radius_lat: int,
    device=None,
) -> torch.Tensor:
    """
    Returns a [1, 1, H, W] mask (broadcastable over B, C, T dims) that is 1.0
    inside the tile core and feathers to 0 at the padding edges using a box
    blur applied to a hard mask.

    H, W and all coordinates are in LATENT space.
    """
    mask = torch.zeros(1, 1, H, W, dtype=torch.float32, device=device)
    mask[0, 0, tile_y1:tile_y2, tile_x1:tile_x2] = 1.0

    if blur_radius_lat > 0:
        # Reflect-pad → box-blur (average pooling approximation) → crop back
        k = blur_radius_lat * 2 + 1
        pad = blur_radius_lat
        padded = F.pad(mask, (pad, pad, pad, pad), mode="reflect")
        blurred = F.avg_pool2d(padded, kernel_size=k, stride=1, padding=0)
        # avg_pool2d reduces size — slice to match original
        mask = blurred[:, :, :H, :W]

    return mask  # [1, 1, H, W]


# ─────────────────────────────────────────────────────────────────────────────
# Tile compositor
# ─────────────────────────────────────────────────────────────────────────────

class _LatentTileProcessor:
    """
    Holds the evolving latent tensor and processes one spatial tile at a time.

    Supports both 4-D image latents [B, C, H, W] and
    5-D video latents [B, C, T, H, W].
    Spatial tiling always operates on the last two dimensions (H, W).
    """

    def __init__(
        self,
        latent_samples: torch.Tensor,
        model, positive, negative,
        seed, steps, cfg, sampler_name, scheduler, denoise,
        mask_blur_lat: int,
        custom_sampler=None, custom_sigmas=None,
    ):
        self.samples = latent_samples.clone().float()
        self.is_5d   = latent_samples.ndim == 5
        self.model   = model
        self.positive = positive
        self.negative = negative
        self.seed    = seed
        self.steps   = steps
        self.cfg     = cfg
        self.sampler_name = sampler_name
        self.scheduler    = scheduler
        self.denoise      = denoise
        self.mask_blur_lat = mask_blur_lat
        self.custom_sampler = custom_sampler
        self.custom_sigmas  = custom_sigmas

        # Spatial dims (last two regardless of 4D/5D)
        self.H = self.samples.shape[-2]
        self.W = self.samples.shape[-1]

    def _spatial_crop(self, y1, x1, y2, x2) -> dict:
        if self.is_5d:
            return {"samples": self.samples[:, :, :, y1:y2, x1:x2]}
        else:
            return {"samples": self.samples[:, :, y1:y2, x1:x2]}

    def _spatial_paste(
        self,
        tile_samples: torch.Tensor,
        y1: int, x1: int,
        core_y1: int, core_x1: int,
        core_y2: int, core_x2: int,
        mask: torch.Tensor,            # [1, 1, H, W]
    ):
        """
        Alpha-composite tile_samples (cropped to core region) back into self.samples.
        mask must be full spatial size [1, 1, H, W].
        """
        # Crop tile to the core region (relative to the padded crop origin)
        dy1 = core_y1 - y1
        dx1 = core_x1 - x1
        dy2 = dy1 + (core_y2 - core_y1)
        dx2 = dx1 + (core_x2 - core_x1)

        if self.is_5d:
            core_tile = tile_samples[:, :, :, dy1:dy2, dx1:dx2]
            canvas    = self.samples.clone()
            canvas[:, :, :, core_y1:core_y2, core_x1:core_x2] = core_tile
        else:
            core_tile = tile_samples[:, :, dy1:dy2, dx1:dx2]
            canvas    = self.samples.clone()
            canvas[:, :, core_y1:core_y2, core_x1:core_x2] = core_tile

        # mask [1, 1, H, W] broadcasts over B, C (and T for 5D)
        if self.is_5d:
            mask5 = mask.unsqueeze(2)    # [1, 1, 1, H, W]
            self.samples = self.samples * (1.0 - mask5) + canvas * mask5
        else:
            self.samples = self.samples * (1.0 - mask) + canvas * mask

    def process_tile(
        self,
        pad_x1: int, pad_y1: int, pad_x2: int, pad_y2: int,   # padded crop (latent)
        core_x1: int, core_y1: int, core_x2: int, core_y2: int, # core tile (latent)
    ):
        """
        Crop the padded region → sample → composite core back with soft mask.
        """
        tile_dict = self._spatial_crop(pad_y1, pad_x1, pad_y2, pad_x2)

        sampled = _do_sample(
            self.model, self.seed, self.steps, self.cfg,
            self.sampler_name, self.scheduler,
            self.positive, self.negative,
            tile_dict, self.denoise,
            self.custom_sampler, self.custom_sigmas,
        )

        mask = _build_latent_mask(
            self.H, self.W,
            core_y1, core_x1, core_y2, core_x2,
            self.mask_blur_lat,
            device=self.samples.device,
        )

        self._spatial_paste(
            sampled["samples"],
            pad_y1, pad_x1,
            core_y1, core_x1, core_y2, core_x2,
            mask,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Grid helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pixel_to_lat(px: int) -> int:
    """Convert a pixel-space measurement to latent-space units."""
    return max(1, px // LATENT_SCALE)


def _tile_regions(
    xi: int, yi: int,
    eff_tw: int, eff_th: int,
    padding: int,
    W: int, H: int,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """
    Returns (padded_crop, core_region) both in latent-space coordinates.
    padded_crop: (x1, y1, x2, y2) includes padding for model context.
    core_region: (x1, y1, x2, y2) the tile's "owned" pixels (no overlap).
    """
    cx1 = xi * eff_tw
    cy1 = yi * eff_th
    cx2 = min(cx1 + eff_tw, W)
    cy2 = min(cy1 + eff_th, H)

    px1 = max(cx1 - padding, 0)
    py1 = max(cy1 - padding, 0)
    px2 = min(cx2 + padding, W)
    py2 = min(cy2 + padding, H)

    return (px1, py1, px2, py2), (cx1, cy1, cx2, cy2)


# ─────────────────────────────────────────────────────────────────────────────
# ComfyUI node
# ─────────────────────────────────────────────────────────────────────────────

class WanVaceTiledSampler:
    """
    Tiled i2i sampler for Wan 2.1 Vace video generation.

    Operates entirely in latent space — no per-tile VAE encode/decode —
    so it works correctly with Wan's 3D video VAE without shape mismatches.
    Connect WanVaceToVideo's latent output directly to this node, then
    feed this node's latent output into VAE Decode.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": (
                    "LATENT",
                    {"tooltip": "Video latent from WanVaceToVideo."},
                ),
                "model": (
                    "MODEL",
                    {"tooltip": "The Wan video model used for sampling each tile."},
                ),
                "positive": (
                    "CONDITIONING",
                    {"tooltip": "Positive conditioning — use WanVaceToVideo's positive output."},
                ),
                "negative": (
                    "CONDITIONING",
                    {"tooltip": "Negative conditioning — use WanVaceToVideo's negative output."},
                ),
                "seed":   ("INT",   {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps":  ("INT",   {"default": 20, "min": 1, "max": 10000, "step": 1}),
                "cfg":    ("FLOAT", {"default": 6.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler":    (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01,
                        "tooltip": "Denoising strength per tile. 0.1–0.3 refines without changing composition.",
                    },
                ),
                "mode_type": (list(MODES.keys()),),
                "tile_width": (
                    "INT",
                    {
                        "default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Tile width in pixel units (divided by 8 internally for latent space).",
                    },
                ),
                "tile_height": (
                    "INT",
                    {
                        "default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Tile height in pixel units (divided by 8 internally for latent space).",
                    },
                ),
                "mask_blur": (
                    "INT",
                    {
                        "default": 8, "min": 0, "max": 64, "step": 1,
                        "tooltip": "Blur radius for tile boundary blending (in pixel units, scaled to latent).",
                    },
                ),
                "tile_padding": (
                    "INT",
                    {
                        "default": 32, "min": 0, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Extra context padding around each tile in pixel units.",
                    },
                ),
                "seam_fix_mode":      (list(SEAM_FIX_MODES.keys()),),
                "seam_fix_denoise":   ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seam_fix_width":     ("INT",   {"default": 64, "min": 0, "max": MAX_RESOLUTION, "step": 8}),
                "seam_fix_mask_blur": ("INT",   {"default": 8,  "min": 0, "max": 64, "step": 1}),
                "seam_fix_padding":   ("INT",   {"default": 16, "min": 0, "max": MAX_RESOLUTION, "step": 8}),
                "force_uniform_tiles": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Distribute tiles evenly across the video so all tiles are the same size.",
                    },
                ),
            },
            "optional": {
                "custom_sampler": ("SAMPLER",),
                "custom_sigmas":  ("SIGMAS",),
            },
        }

    RETURN_TYPES  = ("LATENT",)
    RETURN_NAMES  = ("latent",)
    FUNCTION      = "sample"
    CATEGORY      = "video/upscaling"
    DESCRIPTION   = (
        "Tiled i2i sampler for Wan 2.1 Vace video. "
        "Tiles the latent spatially (all temporal frames per tile) and runs "
        "KSampler on each tile. Works in latent space — no per-tile VAE "
        "encode/decode — so it is compatible with Wan's 3D video VAE."
    )

    # ─────────────────────────────────────────────────────────────────────────

    def sample(
        self,
        latent, model, positive, negative,
        seed, steps, cfg, sampler_name, scheduler, denoise,
        mode_type, tile_width, tile_height, mask_blur, tile_padding,
        seam_fix_mode, seam_fix_denoise, seam_fix_width,
        seam_fix_mask_blur, seam_fix_padding,
        force_uniform_tiles,
        custom_sampler=None, custom_sigmas=None,
    ):
        samples = latent["samples"]
        # Pass-through any extra keys (noise_mask, etc.)
        extra_keys = {k: v for k, v in latent.items() if k != "samples"}

        # Spatial dimensions are always the last two
        H_lat = samples.shape[-2]
        W_lat = samples.shape[-1]

        # Convert pixel-space tile params to latent space
        tw_lat  = _pixel_to_lat(tile_width)
        th_lat  = _pixel_to_lat(tile_height)
        pad_lat = _pixel_to_lat(tile_padding)

        # Grid
        cols = max(1, math.ceil(W_lat / tw_lat))
        rows = max(1, math.ceil(H_lat / th_lat))

        if force_uniform_tiles:
            eff_tw = max(1, math.ceil(W_lat / cols))
            eff_th = max(1, math.ceil(H_lat / rows))
        else:
            eff_tw = tw_lat
            eff_th = th_lat

        logger.info(
            "WanVaceTiledSampler: latent %s  grid %dx%d  eff tile %dx%d (latent units)",
            list(samples.shape), cols, rows, eff_tw, eff_th,
        )

        blur_lat = max(0, mask_blur // LATENT_SCALE)

        proc = _LatentTileProcessor(
            latent_samples=samples,
            model=model, positive=positive, negative=negative,
            seed=seed, steps=steps, cfg=cfg,
            sampler_name=sampler_name, scheduler=scheduler,
            denoise=denoise,
            mask_blur_lat=blur_lat,
            custom_sampler=custom_sampler,
            custom_sigmas=custom_sigmas,
        )

        # ── Main redraw pass ──────────────────────────────────────────────
        mode = MODES[mode_type]

        if mode == MODES["Linear"]:
            coords = [(xi, yi) for yi in range(rows) for xi in range(cols)]
            self._run_pass(proc, coords, eff_tw, eff_th, pad_lat, W_lat, H_lat)

        elif mode == MODES["Chess"]:
            white = [(xi, yi) for yi in range(rows) for xi in range(cols) if (xi + yi) % 2 == 0]
            black = [(xi, yi) for yi in range(rows) for xi in range(cols) if (xi + yi) % 2 == 1]
            self._run_pass(proc, white, eff_tw, eff_th, pad_lat, W_lat, H_lat)
            self._run_pass(proc, black, eff_tw, eff_th, pad_lat, W_lat, H_lat)

        # mode == "None" → skip, still apply seam fix below

        # ── Seam fix pass ─────────────────────────────────────────────────
        sf_mode = SEAM_FIX_MODES[seam_fix_mode]
        if sf_mode != SEAM_FIX_MODES["None"]:
            sf_pad_lat  = _pixel_to_lat(seam_fix_padding)
            sf_blur_lat = max(0, seam_fix_mask_blur // LATENT_SCALE)
            sf_w_lat    = _pixel_to_lat(seam_fix_width)

            orig_denoise    = proc.denoise
            orig_blur       = proc.mask_blur_lat
            proc.denoise      = seam_fix_denoise
            proc.mask_blur_lat = sf_blur_lat

            self._apply_seam_fix(
                proc, sf_mode, rows, cols, eff_tw, eff_th,
                sf_w_lat, sf_pad_lat, W_lat, H_lat,
            )

            proc.denoise      = orig_denoise
            proc.mask_blur_lat = orig_blur

        result = {"samples": proc.samples}
        result.update(extra_keys)
        return (result,)

    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _run_pass(
        proc: _LatentTileProcessor,
        coords: List[Tuple[int, int]],
        eff_tw: int, eff_th: int,
        padding: int,
        W: int, H: int,
    ):
        for xi, yi in tqdm(coords, desc="WanVace tiles", unit="tile"):
            padded, core = _tile_regions(xi, yi, eff_tw, eff_th, padding, W, H)
            proc.process_tile(*padded, *core)

    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _apply_seam_fix(
        proc: _LatentTileProcessor,
        sf_mode: int,
        rows: int, cols: int,
        eff_tw: int, eff_th: int,
        seam_w: int,
        padding: int,
        W: int, H: int,
    ):
        if sf_mode == SEAM_FIX_MODES["Band Pass"]:
            # ── Vertical seams ────────────────────────────────────────────
            for xi in range(1, cols):
                xc   = xi * eff_tw
                cx1  = max(xc - seam_w // 2, 0)
                cx2  = min(xc + seam_w // 2, W)
                padded = (max(cx1 - padding, 0), 0, min(cx2 + padding, W), H)
                core   = (cx1, 0, cx2, H)
                proc.process_tile(*padded, *core)

            # ── Horizontal seams ──────────────────────────────────────────
            for yi in range(1, rows):
                yc   = yi * eff_th
                cy1  = max(yc - seam_w // 2, 0)
                cy2  = min(yc + seam_w // 2, H)
                padded = (0, max(cy1 - padding, 0), W, min(cy2 + padding, H))
                core   = (0, cy1, W, cy2)
                proc.process_tile(*padded, *core)

        elif sf_mode in (
            SEAM_FIX_MODES["Half Tile"],
            SEAM_FIX_MODES["Half Tile + Intersections"],
        ):
            half_w = eff_tw // 2
            half_h = eff_th // 2

            # ── Vertical seam strips (one segment per row) ────────────────
            for xi in range(1, cols):
                xc  = xi * eff_tw
                sx1 = max(xc - half_w, 0)
                sx2 = min(xc + half_w, W)
                for yi in range(rows):
                    ty1 = yi * eff_th
                    ty2 = min(ty1 + eff_th, H)
                    padded = (
                        max(sx1 - padding, 0), max(ty1 - padding, 0),
                        min(sx2 + padding, W), min(ty2 + padding, H),
                    )
                    core = (sx1, ty1, sx2, ty2)
                    proc.process_tile(*padded, *core)

            # ── Horizontal seam strips (one segment per column) ───────────
            for yi in range(1, rows):
                yc  = yi * eff_th
                sy1 = max(yc - half_h, 0)
                sy2 = min(yc + half_h, H)
                for xi in range(cols):
                    tx1 = xi * eff_tw
                    tx2 = min(tx1 + eff_tw, W)
                    padded = (
                        max(tx1 - padding, 0), max(sy1 - padding, 0),
                        min(tx2 + padding, W), min(sy2 + padding, H),
                    )
                    core = (tx1, sy1, tx2, sy2)
                    proc.process_tile(*padded, *core)

            # ── Intersection corners ──────────────────────────────────────
            if sf_mode == SEAM_FIX_MODES["Half Tile + Intersections"]:
                for yi in range(1, rows):
                    for xi in range(1, cols):
                        xc  = xi * eff_tw
                        yc  = yi * eff_th
                        ix1 = max(xc - half_w, 0)
                        ix2 = min(xc + half_w, W)
                        iy1 = max(yc - half_h, 0)
                        iy2 = min(yc + half_h, H)
                        padded = (
                            max(ix1 - padding, 0), max(iy1 - padding, 0),
                            min(ix2 + padding, W), min(iy2 + padding, H),
                        )
                        core = (ix1, iy1, ix2, iy2)
                        proc.process_tile(*padded, *core)
