import logging
import random
from typing import Annotated

import numpy as np
from pydantic import Field

from ledfx.color import parse_color
from ledfx.configuration.fields import (
    CoercedFloat,
    CoercedInt,
    Color,
    OneOf,
    VirtualId,
    VirtualIdStr,
)
from ledfx.configuration.plugin import TypedConfig
from ledfx.effects.audio import AudioReactiveEffect
from ledfx.effects.scan_and_flare import Sparkle, is_alive

_LOGGER = logging.getLogger(__name__)


class FlareAudioEffect(AudioReactiveEffect):
    """The sparkles of Scan and Flare on their own, on a black background.

    Beats above the threshold spawn sparkles behind the scan eye of the Scan
    effect on scan_virtual, travelling its way, as in Scan and Flare; without
    a scan_virtual they spawn at random places. trigger() fills the whole
    strip with sparkles that fade out over flash_time.
    """

    NAME = "Flare"
    CATEGORY = "Classic"

    class Config(AudioReactiveEffect.Config):
        color: Color = Field("#FFFFFF", description="Color of the sparkles")
        sparkles_max: CoercedInt = Field(
            10, description="max number of sparkles", ge=1, le=20
        )
        sparkles_size: CoercedFloat = Field(
            3.0, description="Width of a sparkle in % of the strip", ge=0.5, le=30
        )
        sparkles_time: CoercedFloat = Field(
            1.0, description="secs to die off", ge=0.01, le=2
        )
        sparkles_threshold: CoercedFloat = Field(
            0.6, description="level to trigger", ge=0.1, le=0.9
        )
        speed: CoercedInt = Field(
            50, description="Sparkle travel in % of the strip per second", ge=0, le=100
        )
        flash_time: CoercedFloat = Field(
            1.0, description="secs for a triggered flash to fade out", ge=0.1, le=5
        )
        scan_virtual: VirtualId = Field(
            VirtualIdStr(""),
            description="Virtual running Scan: sparkles spawn at its scan eye. "
            "Empty: random places",
        )
        frequency_range: Annotated[
            str, OneOf(list(AudioReactiveEffect.POWER_FUNCS_MAPPING.keys()))
        ] = Field(
            "Lows (beat+bass)", description="Frequency range for the beat detection"
        )

    config = TypedConfig(Config)

    def on_activate(self, pixel_count):
        self.power = 0
        self.sparkles = []
        self.flash_requested = False

    def config_updated(self, config):
        self.color = np.array(parse_color(self.config.color), dtype=float)
        self.background_color = np.array(
            parse_color(self.config.background_color), dtype=float
        )
        self.power_func = self.POWER_FUNCS_MAPPING[self.config.frequency_range]

    def audio_data_updated(self, data):
        self.power = getattr(data, self.power_func)() * 2

    def trigger(self):
        """Fill the strip with sparkles on the next frame."""
        self.flash_requested = True

    def _scan_eye(self, width):
        """Spawn position and direction behind the scan eye on scan_virtual."""
        virtual = self._ledfx.virtuals._virtuals.get(self.config.scan_virtual)
        scan = getattr(virtual, "active_effect", None)
        if not all(
            hasattr(scan, a) for a in ("scan_pos", "returning", "scan_width_pixels")
        ):
            return None
        n = self.pixel_count
        scale = n / scan.pixel_count
        pos = int(scan.scan_pos * scale)
        if scan.returning:
            pos, direction = (pos + int(scan.scan_width_pixels * scale)) % n, -1
        else:
            pos, direction = (pos - width) % n, 1
        # flip is applied after render: map onto the strip as this effect flips it
        if scan.config.flip != self.config.flip:
            pos, direction = (n - pos - width) % n, -direction
        return pos, direction

    def _spawn(self, pos, width, die_off, direction=None):
        direction = direction or random.choice((-1, 1))
        speed = self.pixel_count / 100.0 * self.config.speed * direction
        self.sparkles.append(
            Sparkle(self.now, pos, width, speed, die_off, self.color.copy())
        )

    def render(self):
        width = max(1, int(self.pixel_count * self.config.sparkles_size / 100))

        for sparkle in self.sparkles:
            sparkle.age(self.now, self.passed, self.pixel_count)
        self.sparkles = list(filter(is_alive, self.sparkles))

        if self.flash_requested:
            self.flash_requested = False
            # One sparkle per sparkle width, so the flash covers the whole strip
            for pos in range(0, self.pixel_count, width):
                self._spawn(pos, width, self.config.flash_time)
        elif (
            len(self.sparkles) < self.config.sparkles_max
            and self.power > self.config.sparkles_threshold * 2
        ):
            pos, direction = self._scan_eye(width) or (
                random.randrange(self.pixel_count),
                None,
            )
            self._spawn(pos, width, self.config.sparkles_time, direction)

        self.pixels[:] = self.background_color * self.config.background_brightness
        for sparkle in self.sparkles:
            sparkle.render(self.pixels, self.pixel_count)
