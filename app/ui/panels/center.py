"""
Center chase-camera panel for the TransFuser UI.

This panel displays a third-person RGB chase camera mounted behind the ego.
The feed is UI-only and is not part of the model sensor input.
"""

# stdlib
from collections.abc import Mapping
import os
from typing import Any, Optional
import warnings

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)

# third-party
import numpy as np
import pygame

# local
from app.config import (
    ACCENT_BRAKE,
    ACCENT_THROTTLE,
    CENTER_RECT,
    PANEL_BG,
    TEXT_DIM,
    TEXT_PRIMARY,
)
from app.ui.widgets import draw_image_into, draw_titled_section


_MONO_FONT_CANDIDATES = "consolas,couriernew,dejavusansmono,monospace"
_FONT_TITLE_SIZE = 22
_FONT_MONO_SIZE = 14
_HUD_H = 36
_STEER_BAR_W = 120
_STEER_BAR_H = 6


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp `value` into the inclusive range [`lo`, `hi`]."""
    return max(lo, min(hi, float(value)))


def _control_value(control: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    """Read a numeric control value from `control`, falling back defensively."""
    try:
        return float(control.get(key, default))
    except (TypeError, ValueError):
        return default


def _valid_rgb_like_image(image: Optional[np.ndarray]) -> bool:
    """Return True when `image` has the HxWx3 shape expected by draw_image_into."""
    return isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3


def _fitted_image_rect(image: np.ndarray, dst: pygame.Rect) -> pygame.Rect:
    """Return the aspect-preserved image rect used inside `dst`."""
    src_h, src_w = image.shape[:2]
    if src_w <= 0 or src_h <= 0 or dst.w <= 0 or dst.h <= 0:
        return dst.copy()

    scale = min(dst.w / src_w, dst.h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    return pygame.Rect(
        dst.x + (dst.w - new_w) // 2,
        dst.y + (dst.h - new_h) // 2,
        new_w,
        new_h,
    )


class CenterPanel:
    """Render the center third-person chase-camera panel."""

    def __init__(self, surface: pygame.Surface) -> None:
        """Create a center panel renderer for `surface`."""
        if not pygame.font.get_init():
            pygame.font.init()

        self.surface = surface
        self.font_title = pygame.font.SysFont(
            _MONO_FONT_CANDIDATES, _FONT_TITLE_SIZE, bold=True
        )
        self.font_mono = pygame.font.SysFont(_MONO_FONT_CANDIDATES, _FONT_MONO_SIZE)

    def render(self, state: dict) -> None:
        """Render the chase camera image and HUD from `state`."""
        panel_rect = self.surface.get_rect()
        pygame.draw.rect(self.surface, PANEL_BG, panel_rect)

        image_rect = draw_titled_section(
            self.surface,
            "CHASE VIEW",
            panel_rect,
            self.font_title,
            self.font_mono,
        )

        chase_image = state.get("chase_image")
        draw_image_into(self.surface, chase_image, image_rect, source="bgr")

        if not _valid_rgb_like_image(chase_image):
            return

        control_raw = state.get("control") or {}
        control: Mapping[str, Any] = control_raw if isinstance(control_raw, Mapping) else {}
        speed_kmh = _control_value(state, "speed_kmh", 0.0)

        fitted_rect = _fitted_image_rect(chase_image, image_rect)
        self._draw_hud(
            fitted_rect,
            speed_kmh=speed_kmh,
            throttle=_clamp(_control_value(control, "throttle"), 0.0, 1.0),
            brake=_clamp(_control_value(control, "brake"), 0.0, 1.0),
            steer=_clamp(_control_value(control, "steer"), -1.0, 1.0),
        )

    def _draw_hud(
        self,
        image_rect: pygame.Rect,
        *,
        speed_kmh: float,
        throttle: float,
        brake: float,
        steer: float,
    ) -> None:
        """Draw the translucent bottom HUD over `image_rect`."""
        hud_h = min(_HUD_H, image_rect.h)
        hud_rect = pygame.Rect(image_rect.x, image_rect.bottom - hud_h, image_rect.w, hud_h)

        overlay = pygame.Surface((hud_rect.w, hud_rect.h), pygame.SRCALPHA)
        overlay.fill((*PANEL_BG, 205))
        self.surface.blit(overlay, hud_rect.topleft)

        speed_text = f"SPD {max(0.0, speed_kmh):3.0f} km/h"
        throttle_pct = int(round(throttle * 100.0))
        brake_pct = int(round(brake * 100.0))
        control_text = f"TH {throttle_pct:02d}% / BR {brake_pct:02d}%"

        speed_surf = self.font_mono.render(speed_text, True, TEXT_PRIMARY)
        control_surf = self.font_mono.render(control_text, True, TEXT_PRIMARY)

        text_y = hud_rect.y + (hud_rect.h - speed_surf.get_height()) // 2
        self.surface.blit(speed_surf, (hud_rect.x + 10, text_y))
        self.surface.blit(
            control_surf,
            (hud_rect.right - control_surf.get_width() - 10, text_y),
        )

        self._draw_steering_indicator(hud_rect, steer)
        self._draw_pedal_ticks(hud_rect, control_surf.get_width(), throttle, brake)

    def _draw_steering_indicator(self, hud_rect: pygame.Rect, steer: float) -> None:
        """Draw a centered steering bar with a tick that tracks `steer`."""
        bar_w = min(_STEER_BAR_W, max(20, hud_rect.w - 24))
        bar_x = hud_rect.centerx - bar_w // 2
        bar_y = hud_rect.centery - _STEER_BAR_H // 2
        bar_rect = pygame.Rect(bar_x, bar_y, bar_w, _STEER_BAR_H)

        pygame.draw.rect(self.surface, TEXT_DIM, bar_rect)

        center_x = bar_rect.centerx
        pygame.draw.line(
            self.surface,
            TEXT_PRIMARY,
            (center_x, bar_rect.y - 4),
            (center_x, bar_rect.bottom + 4),
            1,
        )

        tick_span = (bar_rect.w - 2) / 2.0
        tick_x = int(round(center_x + steer * tick_span))
        pygame.draw.line(
            self.surface,
            TEXT_PRIMARY,
            (tick_x, bar_rect.y - 7),
            (tick_x, bar_rect.bottom + 7),
            3,
        )

    def _draw_pedal_ticks(
        self,
        hud_rect: pygame.Rect,
        control_text_w: int,
        throttle: float,
        brake: float,
    ) -> None:
        """Draw small throttle/brake status ticks under the right HUD text."""
        base_w = max(1, control_text_w // 2 - 6)
        base_y = hud_rect.bottom - 7
        throttle_x = hud_rect.right - control_text_w - 10
        brake_x = hud_rect.right - base_w - 10

        throttle_w = int(round(base_w * throttle))
        brake_w = int(round(base_w * brake))
        if throttle_w > 0:
            pygame.draw.rect(
                self.surface,
                ACCENT_THROTTLE,
                (throttle_x, base_y, throttle_w, 3),
            )
        if brake_w > 0:
            pygame.draw.rect(
                self.surface,
                ACCENT_BRAKE,
                (brake_x, base_y, brake_w, 3),
            )


def _make_demo_chase_image(width: int = 800, height: int = 600) -> np.ndarray:
    """Create a synthetic BGR chase frame with a visible rear plate."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = np.clip(170 - 80 * y + 18 * x, 0, 255).astype(np.uint8)
    image[..., 1] = np.clip(150 - 60 * y + 25 * (1.0 - x), 0, 255).astype(np.uint8)
    image[..., 2] = np.clip(95 + 85 * y, 0, 255).astype(np.uint8)

    road_y = int(height * 0.48)
    road_grad = np.linspace(70, 32, height - road_y, dtype=np.uint8)[:, None]
    image[road_y:, :, 0] = road_grad
    image[road_y:, :, 1] = road_grad
    image[road_y:, :, 2] = road_grad

    lane_center = width // 2
    for offset in (-120, 120):
        line_x = lane_center + offset
        image[road_y:, max(0, line_x - 2) : min(width, line_x + 2)] = (220, 220, 220)

    bumper_y = height - 112
    image[bumper_y:, :, :] = (24, 28, 34)
    image[bumper_y : bumper_y + 12, :, :] = (45, 50, 58)

    plate_w, plate_h = 158, 38
    plate_x = (width - plate_w) // 2
    plate_y = height - 74
    image[plate_y : plate_y + plate_h, plate_x : plate_x + plate_w] = (215, 225, 232)
    image[plate_y - 3 : plate_y, plate_x - 4 : plate_x + plate_w + 4] = (8, 10, 12)
    image[
        plate_y + plate_h : plate_y + plate_h + 3,
        plate_x - 4 : plate_x + plate_w + 4,
    ] = (8, 10, 12)
    image[plate_y - 3 : plate_y + plate_h + 3, plate_x - 4 : plate_x] = (8, 10, 12)
    image[
        plate_y - 3 : plate_y + plate_h + 3,
        plate_x + plate_w : plate_x + plate_w + 4,
    ] = (8, 10, 12)

    return image


if __name__ == "__main__":
    pygame.init()
    demo_w, demo_h = CENTER_RECT[2], CENTER_RECT[3]
    preview_surface = pygame.Surface((demo_w, demo_h))

    panel = CenterPanel(preview_surface)
    panel.render(
        {
            "chase_image": _make_demo_chase_image(),
            "control": {"throttle": 0.42, "brake": 0.08, "steer": -0.35},
            "speed_kmh": 47.8,
        }
    )

    preview_path = "center_panel_preview.png"
    pygame.image.save(preview_surface, preview_path)
    pygame.quit()

    print("Created app/ui/panels/center.py")
    print(f"Rendered demo preview: {preview_path}")
    print(f"Preview surface: {demo_w}x{demo_h}")
