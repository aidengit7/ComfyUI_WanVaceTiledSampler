from .wan_vace_tiled_sampler import WanVaceTiledSampler

NODE_CLASS_MAPPINGS = {
    "WanVaceTiledSampler": WanVaceTiledSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanVaceTiledSampler": "Wan Vace Tiled Sampler",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
