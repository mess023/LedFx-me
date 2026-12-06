import logging
from typing import ClassVar

import numpy as np
from pydantic import Field

from ledfx.configuration.fields import CoercedFloat, VirtualId, VirtualIdStr
from ledfx.configuration.plugin import TypedConfig
from ledfx.effects import Effect

_LOGGER = logging.getLogger(__name__)

LAYERS = (1, 2, 3, 4)


def resample(frame: np.ndarray, length: int) -> np.ndarray:
    """Stretch or shrink a (n, 3) frame to (length, 3) by linear interpolation."""
    if len(frame) == length:
        return frame
    src = np.linspace(0, 1, len(frame))
    dst = np.linspace(0, 1, length)
    return np.stack([np.interp(dst, src, frame[:, c]) for c in range(3)], axis=1)


def composite(layers: list[tuple[np.ndarray, float]], length: int) -> np.ndarray:
    """Stack frames bottom to top; black is transparent, brightness is opacity.

    Each pixel's alpha is its brightest channel times the layer opacity, so a
    layer's black background shows the layers beneath it.
    """
    out = np.zeros((length, 3))
    for frame, opacity in layers:
        if opacity <= 0:
            continue
        alpha = frame.max(axis=1, keepdims=True) / 255.0 * opacity
        out = frame * opacity + out * (1 - alpha)
    return out


class LayerMixer(Effect):
    NAME = "Layer Mixer"
    CATEGORY = "Non-Reactive"
    HIDDEN_KEYS: ClassVar[list[str]] = ["background_color", "background_brightness"]

    class Config(Effect.Config):
        layer_1: VirtualId = Field(
            VirtualIdStr(""), description="Bottom layer: virtual to source pixels from"
        )
        opacity_1: CoercedFloat = Field(
            1.0, description="Opacity of layer 1", ge=0.0, le=1.0
        )
        layer_2: VirtualId = Field(
            VirtualIdStr(""), description="Layer 2: virtual to source pixels from"
        )
        opacity_2: CoercedFloat = Field(
            1.0, description="Opacity of layer 2", ge=0.0, le=1.0
        )
        layer_3: VirtualId = Field(
            VirtualIdStr(""), description="Layer 3: virtual to source pixels from"
        )
        opacity_3: CoercedFloat = Field(
            1.0, description="Opacity of layer 3", ge=0.0, le=1.0
        )
        layer_4: VirtualId = Field(
            VirtualIdStr(""), description="Top layer: virtual to source pixels from"
        )
        opacity_4: CoercedFloat = Field(
            1.0, description="Opacity of layer 4", ge=0.0, le=1.0
        )

    config = TypedConfig(Config)

    def _layer_frames(self) -> list[tuple[np.ndarray, float]]:
        # Source frames already carry global brightness; this virtual applies it
        # again, so divide it out once here.
        global_brightness = self._ledfx.config.global_brightness or 1.0
        frames = []
        for n in LAYERS:
            virtual_id = getattr(self.config, f"layer_{n}")
            if not virtual_id or virtual_id == self._virtual.id:
                continue
            virtual = self._ledfx.virtuals._virtuals.get(virtual_id)
            frame = getattr(virtual, "assembled_frame", None)
            if virtual is None or not virtual.active or frame is None:
                continue
            frame = resample(frame, self.pixel_count) / global_brightness
            frames.append(
                (np.clip(frame, 0, 255), getattr(self.config, f"opacity_{n}"))
            )
        return frames

    def render(self):
        self.pixels[:] = composite(self._layer_frames(), self.pixel_count)
