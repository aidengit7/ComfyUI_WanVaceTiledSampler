"""
WanVace Tiled Sampler
─────────────────────────────────────────────────────────────────────────────
A video-compatible adaptation of Ultimate SD Upscale (ssitu) for Wan 2.1 Vace.

Workflow:
    [WanVaceToVideo]
        ├─ positive ──────────────────────────────────────────────────────┐
        ├─ negative ──────────────────────────────────────────────────────┤
        └─ latent  ──► [WanVaceTiledSampler] ──latent──► [VAE Decode]    │
                            ▲                                              │
    [Wan Model] ────────────┤                                             │
    [Wan VAE]   ────────────┤                                             │
    positive ───────────────┘◄────────────────────────────────────────────┘
    negative ───────────────┘

The node:
  1. Decodes the input latent to pixel-space video frames.
  2. Splits frames spatially into tiles (all frames per tile = temporal coherence).
  3. For each tile: encode → KSample → decode → alpha-composite back.
  4. Optionally fixes seams between tiles.
  5. Re-encodes the refined frames and returns a LATENT.

Notes:
  • tile_width / tile_height are in PIXEL space, not latent space.
  • All frames in the video are encoded and sampled together per tile,
    so the temporal structure is preserved.
  • A Wan VAE is required for the per-tile encode/decode cycle even though
    WanVaceToVideo also uses one internally.
  • Keep denoise low (0.1–0.35) to refine without changing composition.
"""

import math
import logging
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageDraw
from tqdm import tqdm

import comfy
from nodes import common_ksampler, VAEEncode, VAEDecode

logger = logging.getLogger(__name__)

MAX_RESOLUTION = 8192

# ─────────────────────────────────────────────────────────────────────────────
# Mode enumerations (mirrors usdu.USDUMode / USDUSFMode)
# ─────────────────────────────────────────────────────────────────────────────

MODES = {
    "Linear": 0,   # Row-by-row, left-to-right
    "Chess":  1,   # Checkerboard – white squares first, then black
    "None":   2,   # Skip redraw (useful when only seam-fix is needed)
}

SEAM_FIX_MODES = {
    "None":                       0,
    "Band Pass":                  1,  # Thin strip along each seam line
    "Half Tile":                  2,  # Half-tile overlap strip along each seam
    "Half Tile + Intersections":  3,  # Half Tile + corner intersections
}


# ─────────────────────────────────────────────────────────────────────────────
# Sampling helper
# ─────────────────────────────────────────────────────────────────────────────

def _do_sample(
    model, seed: int, steps: int, cfg: float,
    sampler_name: str, scheduler: str,
    positive, negative, latent_dict: dict, denoise: float,
    custom_sampler=None, custom_sigmas=None,
) -> dict:
    """Run KSampler (or SamplerCustom) and return the samples dict."""
    if custom_sampler is not None and custom_sigmas is not None:
        try:
            from comfy_extras.nodes_custom_sampler import SamplerCustom
        except ImportError:
            logger.warning("SamplerCustom not available – falling back to common_ksampler.")
            custom_sampler = custom_sigmas = None

    if custom_sampler is not None and custom_sigmas is not None:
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

    (samples,) = common_ksampler(
        model, seed, steps, cfg, sampler_name, scheduler,
        positive, negative, latent_dict, denoise=denoise,
    )
    return samples


# ─────────────────────────────────────────────────────────────────────────────
# Mask builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_tile_mask(
    img_w: int, img_h: int,
    x1: int, y1: int, x2: int, y2: int,
    blur: int,
) -> Image.Image:
    """
    Create a white-on-black PIL 'L' mask for the tile region (x1,y1)-(x2,y2).
    Optional Gaussian blur softens the boundary for smooth compositing.
    """
    mask = Image.new("L", (img_w, img_h), 0)
    ImageDraw.Draw(mask).rectangle([x1, y1, x2 - 1, y2 - 1], fill=255)
    if blur > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(blur))
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Tile crop calculator
# ─────────────────────────────────────────────────────────────────────────────

def _tile_crop(
    tx: int, ty: int,
    tile_w: int, tile_h: int,
    padding: int,
    full_w: int, full_h: int,
) -> Tuple[int, int, int, int]:
    """
    Return pixel crop region (x1, y1, x2, y2) for tile at grid position (tx, ty),
    expanded by `padding` and clamped to image bounds.
    """
    x1 = tx * tile_w
    y1 = ty * tile_h
    x2 = min(x1 + tile_w, full_w)
    y2 = min(y1 + tile_h, full_h)

    # Apply padding
    x1 = max(x1 - padding, 0)
    y1 = max(y1 - padding, 0)
    x2 = min(x2 + padding, full_w)
    y2 = min(y2 + padding, full_h)
    return x1, y1, x2, y2


# ─────────────────────────────────────────────────────────────────────────────
# Core tile processor
# ─────────────────────────────────────────────────────────────────────────────

class _TileProcessor:
    """
    Stateful helper that holds the evolving pixel-space frames tensor and
    exposes a method to process one spatial tile across ALL frames.

    frames: float32 tensor [F, H, W, C]  (ComfyUI pixel convention, 0-1)
    """

    def __init__(
        self,
        frames: torch.Tensor,
        vae,
        vae_encoder: VAEEncode,
        vae_decoder: VAEDecode,
        model,
        positive, negative,
        seed: int, steps: int, cfg: float,
        sampler_name: str, scheduler: str,
        denoise: float,
        mask_blur: int,
        custom_sampler=None,
        custom_sigmas=None,
    ):
        self.frames = frames                # [F, H, W, C]  – mutated in place
        self.vae = vae
        self.vae_encoder = vae_encoder
        self.vae_decoder = vae_decoder
        self.model = model
        self.positive = positive
        self.negative = negative
        self.seed = seed
        self.steps = steps
        self.cfg = cfg
        self.sampler_name = sampler_name
        self.scheduler = scheduler
        self.denoise = denoise
        self.mask_blur = mask_blur
        self.custom_sampler = custom_sampler
        self.custom_sigmas = custom_sigmas

    # ── main per-tile entry point ─────────────────────────────────────────

    def process_tile(
        self,
        crop_region: Tuple[int, int, int, int],
        tile_size: Tuple[int, int],       # (width, height) to encode at
        mask_image: Image.Image,          # full-frame PIL 'L' mask
    ) -> None:
        """
        Encode tile → sample → decode → composite back into self.frames.
        crop_region and tile_size are in pixel space.
        All F frames are processed together, preserving temporal structure.
        """
        x1, y1, x2, y2 = crop_region
        tile_w, tile_h = tile_size        # desired encoding resolution

        F, H, W, C = self.frames.shape

        # ── crop all frames to this tile region ──────────────────────────
        tile_frames = self.frames[:, y1:y2, x1:x2, :]   # [F, crop_h, crop_w, C]
        orig_h, orig_w = tile_frames.shape[1], tile_frames.shape[2]

        # ── resize to encoding resolution (must be multiples of 8) ──────
        if orig_h != tile_h or orig_w != tile_w:
            t = tile_frames.permute(0, 3, 1, 2)          # [F, C, H, W]
            t = F_.interpolate(t, size=(tile_h, tile_w), mode="bilinear", align_corners=False)
            tile_frames = t.permute(0, 2, 3, 1)          # [F, H, W, C]

        # ── encode ───────────────────────────────────────────────────────
        (latent_dict,) = self.vae_encoder.encode(self.vae, tile_frames)

        # ── sample ───────────────────────────────────────────────────────
        sampled = _do_sample(
            self.model, self.seed, self.steps, self.cfg,
            self.sampler_name, self.scheduler,
            self.positive, self.negative, latent_dict, self.denoise,
            self.custom_sampler, self.custom_sigmas,
        )

        # ── decode ───────────────────────────────────────────────────────
        (decoded,) = self.vae_decoder.decode(self.vae, sampled)
        # decoded: [F, tile_h, tile_w, C]

        # ── resize decoded back to original crop dimensions ──────────────
        if decoded.shape[1] != orig_h or decoded.shape[2] != orig_w:
            d = decoded.permute(0, 3, 1, 2)
            d = F_.interpolate(d, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            decoded = d.permute(0, 2, 3, 1)

        # ── composite back using the mask ─────────────────────────────────
        # mask_image: PIL 'L', full-frame size (W, H)
        mask_np = np.array(mask_image, dtype=np.float32) / 255.0   # [H, W]
        mask_t  = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(-1)  # [1, H, W, 1]

        # Build full-frame canvas, paste the decoded tile, blend
        canvas = self.frames.clone()
        canvas[:, y1:y2, x1:x2, :] = decoded

        self.frames = self.frames * (1.0 - mask_t) + canvas * mask_t


# Alias to avoid shadowing the built-in `F` from torch
F_ = F


# ─────────────────────────────────────────────────────────────────────────────
# ComfyUI node
# ─────────────────────────────────────────────────────────────────────────────

class WanVaceTiledSampler:
    """
    Tiled i2i sampler for Wan 2.1 Vace video generation.

    Accepts the latent output of WanVaceToVideo, refines it with spatially-tiled
    sampling (using the same tiling strategy as Ultimate SD Upscale), and returns
    the result as a LATENT for VAE Decode.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # ── Core inputs ──────────────────────────────────────────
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
                    {"tooltip": "Positive conditioning from WanVaceToVideo output."},
                ),
                "negative": (
                    "CONDITIONING",
                    {"tooltip": "Negative conditioning from WanVaceToVideo output."},
                ),
                "vae": (
                    "VAE",
                    {"tooltip": "Wan VAE — used to encode and decode each tile clip."},
                ),
                # ── Sampling params ──────────────────────────────────────
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 0xffffffffffffffff},
                ),
                "steps": (
                    "INT",
                    {"default": 20, "min": 1, "max": 10000, "step": 1},
                ),
                "cfg": (
                    "FLOAT",
                    {"default": 6.0, "min": 0.0, "max": 100.0},
                ),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler":    (comfy.samplers.KSampler.SCHEDULERS,),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.2,
                        "min": 0.0, "max": 1.0, "step": 0.01,
                        "tooltip": (
                            "Denoising strength per tile. "
                            "Low values (0.1-0.3) refine without changing composition."
                        ),
                    },
                ),
                # ── Tile params ──────────────────────────────────────────
                "mode_type": (
                    list(MODES.keys()),
                    {"tooltip": "Tile processing order."},
                ),
                "tile_width": (
                    "INT",
                    {
                        "default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Tile width in pixels.",
                    },
                ),
                "tile_height": (
                    "INT",
                    {
                        "default": 512, "min": 64, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Tile height in pixels.",
                    },
                ),
                "mask_blur": (
                    "INT",
                    {
                        "default": 8, "min": 0, "max": 64, "step": 1,
                        "tooltip": "Blur radius for tile boundary masks.",
                    },
                ),
                "tile_padding": (
                    "INT",
                    {
                        "default": 32, "min": 0, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Overlap padding added around each tile before encoding.",
                    },
                ),
                # ── Seam fix params ──────────────────────────────────────
                "seam_fix_mode": (
                    list(SEAM_FIX_MODES.keys()),
                    {"tooltip": "Strategy for blending tile seam artifacts."},
                ),
                "seam_fix_denoise": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "seam_fix_width": (
                    "INT",
                    {
                        "default": 64, "min": 0, "max": MAX_RESOLUTION, "step": 8,
                        "tooltip": "Width of the Band Pass seam strip (pixels).",
                    },
                ),
                "seam_fix_mask_blur": (
                    "INT",
                    {"default": 8, "min": 0, "max": 64, "step": 1},
                ),
                "seam_fix_padding": (
                    "INT",
                    {"default": 16, "min": 0, "max": MAX_RESOLUTION, "step": 8},
                ),
                # ── Misc ─────────────────────────────────────────────────
                "force_uniform_tiles": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Force all tiles to exactly tile_width × tile_height. "
                            "Recommended for video models to avoid irregular spatial sizes."
                        ),
                    },
                ),
            },
            "optional": {
                "custom_sampler": (
                    "SAMPLER",
                    {"tooltip": "Custom sampler — requires custom_sigmas to activate."},
                ),
                "custom_sigmas": (
                    "SIGMAS",
                    {"tooltip": "Custom noise schedule — requires custom_sampler to activate."},
                ),
            },
        }

    RETURN_TYPES  = ("LATENT",)
    RETURN_NAMES  = ("latent",)
    FUNCTION      = "sample"
    CATEGORY      = "video/upscaling"
    DESCRIPTION   = (
        "Tiled i2i sampler for Wan 2.1 Vace video. "
        "Accepts WanVaceToVideo latent, refines it tile-by-tile across spatial "
        "dimensions (all frames per tile), and returns LATENT for VAE Decode."
    )

    # ─────────────────────────────────────────────────────────────────────
    def sample(
        self,
        latent, model, positive, negative, vae,
        seed, steps, cfg, sampler_name, scheduler, denoise,
        mode_type, tile_width, tile_height, mask_blur, tile_padding,
        seam_fix_mode, seam_fix_denoise, seam_fix_width,
        seam_fix_mask_blur, seam_fix_padding,
        force_uniform_tiles,
        custom_sampler=None, custom_sigmas=None,
    ):
        vae_encoder = VAEEncode()
        vae_decoder = VAEDecode()

        # ── 1. Decode input latent to pixel frames ────────────────────────
        # VAEDecode with Wan VAE returns [F, H, W, C] (frames in batch dim)
        (frames,) = vae_decoder.decode(vae, latent)
        frames = frames.clone().float()   # [F, H, W, C]
        num_frames, H, W, C = frames.shape
        logger.info(
            "WanVaceTiledSampler: decoded → %d frames @ %dx%d",
            num_frames, W, H,
        )

        # ── 2. Compute effective tile grid ────────────────────────────────
        cols = max(1, math.ceil(W / tile_width))
        rows = max(1, math.ceil(H / tile_height))

        if force_uniform_tiles:
            # Distribute evenly and round each tile to nearest 8 for VAE
            eff_tw = math.ceil(math.ceil(W / cols) / 8) * 8
            eff_th = math.ceil(math.ceil(H / rows) / 8) * 8
        else:
            eff_tw = tile_width
            eff_th = tile_height

        logger.info(
            "WanVaceTiledSampler: grid %dx%d tiles, effective tile %dx%d px",
            cols, rows, eff_tw, eff_th,
        )

        # ── 3. Build tile processor ───────────────────────────────────────
        proc = _TileProcessor(
            frames=frames,
            vae=vae,
            vae_encoder=vae_encoder,
            vae_decoder=vae_decoder,
            model=model,
            positive=positive,
            negative=negative,
            seed=seed, steps=steps, cfg=cfg,
            sampler_name=sampler_name, scheduler=scheduler,
            denoise=denoise,
            mask_blur=mask_blur,
            custom_sampler=custom_sampler,
            custom_sigmas=custom_sigmas,
        )

        # ── 4. Main redraw pass ───────────────────────────────────────────
        mode = MODES[mode_type]

        if mode == MODES["Linear"]:
            coords = [(xi, yi) for yi in range(rows) for xi in range(cols)]
            self._run_tile_pass(
                proc, coords, eff_tw, eff_th, tile_padding,
                mask_blur, force_uniform_tiles, W, H,
            )

        elif mode == MODES["Chess"]:
            white = [
                (xi, yi)
                for yi in range(rows)
                for xi in range(cols)
                if (xi + yi) % 2 == 0
            ]
            black = [
                (xi, yi)
                for yi in range(rows)
                for xi in range(cols)
                if (xi + yi) % 2 == 1
            ]
            self._run_tile_pass(
                proc, white, eff_tw, eff_th, tile_padding,
                mask_blur, force_uniform_tiles, W, H,
            )
            self._run_tile_pass(
                proc, black, eff_tw, eff_th, tile_padding,
                mask_blur, force_uniform_tiles, W, H,
            )
        # mode == "None" → skip redraw, fall through to optional seam fix

        # ── 5. Seam fix pass ──────────────────────────────────────────────
        sf_mode = SEAM_FIX_MODES[seam_fix_mode]
        if sf_mode != SEAM_FIX_MODES["None"]:
            orig_denoise = proc.denoise
            proc.denoise  = seam_fix_denoise
            self._apply_seam_fix(
                proc, sf_mode, rows, cols, eff_tw, eff_th,
                seam_fix_width, seam_fix_mask_blur, seam_fix_padding, W, H,
            )
            proc.denoise = orig_denoise

        # ── 6. Re-encode refined frames to latent ────────────────────────
        (result_latent,) = vae_encoder.encode(vae, proc.frames)
        logger.info("WanVaceTiledSampler: re-encoded to latent.")
        return (result_latent,)

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _run_tile_pass(
        proc: _TileProcessor,
        tile_coords: List[Tuple[int, int]],
        eff_tw: int, eff_th: int,
        padding: int, mask_blur: int,
        force_uniform: bool,
        W: int, H: int,
    ) -> None:
        """Iterate tile_coords and process each tile."""
        for xi, yi in tqdm(tile_coords, desc="WanVace tiles", unit="tile"):
            crop = _tile_crop(xi, yi, eff_tw, eff_th, padding, W, H)
            x1, y1, x2, y2 = crop

            if force_uniform:
                tile_size = (eff_tw, eff_th)
            else:
                tw = math.ceil((x2 - x1) / 8) * 8
                th = math.ceil((y2 - y1) / 8) * 8
                tile_size = (tw, th)

            mask = _build_tile_mask(W, H, x1, y1, x2, y2, mask_blur)
            proc.process_tile(crop, tile_size, mask)

    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _apply_seam_fix(
        proc: _TileProcessor,
        sf_mode: int,
        rows: int, cols: int,
        eff_tw: int, eff_th: int,
        seam_fix_width: int,
        seam_fix_mask_blur: int,
        seam_fix_padding: int,
        W: int, H: int,
    ) -> None:
        """
        Run extra sampling passes centred on tile seam lines to blend artifacts.

        Band Pass:
            A narrow strip (seam_fix_width pixels) along each seam is resampled.
            The full image height/width is used as the other dimension so the model
            sees context from both sides of the seam.

        Half Tile:
            A strip of width eff_tw/2 (or eff_th/2) centred on each seam is
            resampled tile-by-tile, giving the model a proper spatial context.

        Half Tile + Intersections:
            Half Tile plus an additional pass at every corner where a horizontal
            seam meets a vertical seam.
        """
        def _tile_size(crop):
            x1, y1, x2, y2 = crop
            return (
                math.ceil((x2 - x1) / 8) * 8,
                math.ceil((y2 - y1) / 8) * 8,
            )

        if sf_mode == SEAM_FIX_MODES["Band Pass"]:
            # Vertical seams (column boundaries)
            for xi in range(1, cols):
                xc = xi * eff_tw
                sx1 = max(xc - seam_fix_width // 2, 0)
                sx2 = min(xc + seam_fix_width // 2, W)
                crop = (
                    max(sx1 - seam_fix_padding, 0), 0,
                    min(sx2 + seam_fix_padding, W), H,
                )
                mask = _build_tile_mask(W, H, sx1, 0, sx2, H, seam_fix_mask_blur)
                proc.process_tile(crop, _tile_size(crop), mask)

            # Horizontal seams (row boundaries)
            for yi in range(1, rows):
                yc = yi * eff_th
                sy1 = max(yc - seam_fix_width // 2, 0)
                sy2 = min(yc + seam_fix_width // 2, H)
                crop = (
                    0, max(sy1 - seam_fix_padding, 0),
                    W, min(sy2 + seam_fix_padding, H),
                )
                mask = _build_tile_mask(W, H, 0, sy1, W, sy2, seam_fix_mask_blur)
                proc.process_tile(crop, _tile_size(crop), mask)

        elif sf_mode in (
            SEAM_FIX_MODES["Half Tile"],
            SEAM_FIX_MODES["Half Tile + Intersections"],
        ):
            half_w = eff_tw // 2
            half_h = eff_th // 2

            # Vertical seam strips — one tile-tall segment per row
            for xi in range(1, cols):
                xc = xi * eff_tw
                sx1 = max(xc - half_w, 0)
                sx2 = min(xc + half_w, W)
                for yi in range(rows):
                    ty1 = yi * eff_th
                    ty2 = min(ty1 + eff_th, H)
                    crop = (
                        max(sx1 - seam_fix_padding, 0),
                        max(ty1 - seam_fix_padding, 0),
                        min(sx2 + seam_fix_padding, W),
                        min(ty2 + seam_fix_padding, H),
                    )
                    mask = _build_tile_mask(
                        W, H, sx1, ty1, sx2, ty2, seam_fix_mask_blur
                    )
                    proc.process_tile(crop, _tile_size(crop), mask)

            # Horizontal seam strips — one tile-wide segment per column
            for yi in range(1, rows):
                yc = yi * eff_th
                sy1 = max(yc - half_h, 0)
                sy2 = min(yc + half_h, H)
                for xi in range(cols):
                    tx1 = xi * eff_tw
                    tx2 = min(tx1 + eff_tw, W)
                    crop = (
                        max(tx1 - seam_fix_padding, 0),
                        max(sy1 - seam_fix_padding, 0),
                        min(tx2 + seam_fix_padding, W),
                        min(sy2 + seam_fix_padding, H),
                    )
                    mask = _build_tile_mask(
                        W, H, tx1, sy1, tx2, sy2, seam_fix_mask_blur
                    )
                    proc.process_tile(crop, _tile_size(crop), mask)

            # Corner intersections
            if sf_mode == SEAM_FIX_MODES["Half Tile + Intersections"]:
                for yi in range(1, rows):
                    for xi in range(1, cols):
                        xc = xi * eff_tw
                        yc = yi * eff_th
                        ix1, ix2 = max(xc - half_w, 0), min(xc + half_w, W)
                        iy1, iy2 = max(yc - half_h, 0), min(yc + half_h, H)
                        crop = (
                            max(ix1 - seam_fix_padding, 0),
                            max(iy1 - seam_fix_padding, 0),
                            min(ix2 + seam_fix_padding, W),
                            min(iy2 + seam_fix_padding, H),
                        )
                        mask = _build_tile_mask(
                            W, H, ix1, iy1, ix2, iy2, seam_fix_mask_blur
                        )
                        proc.process_tile(crop, _tile_size(crop), mask)
