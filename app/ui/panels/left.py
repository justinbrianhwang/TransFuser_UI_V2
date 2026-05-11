"""Left-side status panel for ego control and world counts."""

# stdlib
import math
import os
import sys
from typing import Any

# third-party
import pygame

if __name__ == "__main__" and __package__ is None:
    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    )

# local
from app.config import (
    ACCENT_BRAKE,
    ACCENT_THROTTLE,
    PANEL_BG,
    TEXT_DIM,
    TEXT_PRIMARY,
)
from app.ui.widgets import draw_horizontal_bar, draw_label, draw_titled_section


class LeftPanel:
    def __init__(self, surface: pygame.Surface) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        self.surface = surface
        self.font_title = pygame.font.SysFont("consolas,monospace", 15, bold=True)
        self.font_body = pygame.font.SysFont("consolas,monospace", 18)
        self.font_mono = pygame.font.SysFont("consolas,monospace", 20)
        self.font_speed = pygame.font.SysFont("consolas,monospace", 56, bold=True)

    def render(self, state: dict) -> None:
        state_data = state if isinstance(state, dict) else {}
        control = state_data.get("control", {})
        if not isinstance(control, dict):
            control = {}

        throttle = _clamp(_to_float(control.get("throttle", 0.0)), 0.0, 0.75)
        brake = _clamp(_to_float(control.get("brake", 0.0)), 0.0, 1.0)
        steer = _clamp(_to_float(control.get("steer", 0.0)), -1.0, 1.0)
        speed_kmh = _to_float(state_data.get("speed_kmh", 0.0))
        speed_limit = state_data.get("speed_limit", None)
        num_vehicles = int(_to_float(state_data.get("num_vehicles", 0)))
        num_pedestrians = int(_to_float(state_data.get("num_pedestrians", 0)))

        self.surface.fill(PANEL_BG)
        width = self.surface.get_width()
        margin = 18
        section_w = width - margin * 2
        y = 18
        gap = 12

        y = self._render_speed(
            (margin, y, section_w, 164),
            speed_kmh,
            speed_limit,
        ) + gap
        y = self._render_pedal(
            "THROTTLE",
            (margin, y, section_w, 92),
            throttle / 0.75,
            ACCENT_THROTTLE,
            f"{throttle * 100:.0f}%",
        ) + gap
        y = self._render_pedal(
            "BRAKE",
            (margin, y, section_w, 92),
            brake,
            ACCENT_BRAKE,
            f"{brake * 100:.0f}%",
        ) + gap
        y = self._render_steer((margin, y, section_w, 116), steer) + gap
        self._render_world(
            (margin, y, section_w, 104),
            num_vehicles,
            num_pedestrians,
        )

    def _render_speed(
        self,
        rect: tuple[int, int, int, int],
        speed_kmh: float,
        speed_limit: Any,
    ) -> int:
        inner = draw_titled_section(
            self.surface,
            "EGO SPEED",
            rect,
            self.font_title,
            self.font_body,
        )
        speed_text = f"{speed_kmh:.0f}"
        speed_w = self.font_speed.size(speed_text)[0]
        speed_x = inner.x + (inner.w - speed_w) // 2
        draw_label(
            self.surface,
            speed_text,
            (speed_x, inner.y + 10),
            self.font_speed,
            TEXT_PRIMARY,
        )

        if speed_limit is None:
            limit_text = "limit --"
        else:
            limit_text = f"limit {_to_float(speed_limit):.0f} km/h"
        limit_w = self.font_mono.size(limit_text)[0]
        limit_x = inner.x + (inner.w - limit_w) // 2
        draw_label(
            self.surface,
            limit_text,
            (limit_x, inner.y + 78),
            self.font_mono,
            TEXT_DIM,
        )
        return rect[1] + rect[3]

    def _render_pedal(
        self,
        title: str,
        rect: tuple[int, int, int, int],
        value: float,
        color: tuple[int, int, int],
        label: str,
    ) -> int:
        inner = draw_titled_section(
            self.surface,
            title,
            rect,
            self.font_title,
            self.font_body,
        )
        label_w = self.font_mono.size(label)[0]
        bar_rect = (inner.x, inner.y + 16, max(1, inner.w - label_w - 12), 20)
        draw_horizontal_bar(self.surface, bar_rect, value, color)
        draw_label(
            self.surface,
            label,
            (bar_rect[0] + bar_rect[2] + 12, inner.y + 13),
            self.font_mono,
            TEXT_PRIMARY,
        )
        return rect[1] + rect[3]

    def _render_steer(self, rect: tuple[int, int, int, int], steer: float) -> int:
        inner = draw_titled_section(
            self.surface,
            "STEER",
            rect,
            self.font_title,
            self.font_body,
        )
        bar_rect = pygame.Rect(inner.x, inner.y + 16, inner.w, 20)
        draw_horizontal_bar(self.surface, bar_rect, 0.0, TEXT_PRIMARY)

        center_x = bar_rect.x + bar_rect.w // 2
        fill_w = int(round((bar_rect.w / 2) * abs(steer)))
        if fill_w > 0:
            if steer < 0:
                fill_rect = (center_x - fill_w, bar_rect.y, fill_w, bar_rect.h)
            else:
                fill_rect = (center_x, bar_rect.y, fill_w, bar_rect.h)
            pygame.draw.rect(self.surface, TEXT_PRIMARY, fill_rect)
        pygame.draw.line(
            self.surface,
            PANEL_BG,
            (center_x, bar_rect.y),
            (center_x, bar_rect.y + bar_rect.h),
            2,
        )

        steer_text = f"{steer:+.2f}"
        steer_w = self.font_mono.size(steer_text)[0]
        steer_x = inner.x + (inner.w - steer_w) // 2
        draw_label(
            self.surface,
            steer_text,
            (steer_x, inner.y + 50),
            self.font_mono,
            TEXT_PRIMARY,
        )
        return rect[1] + rect[3]

    def _render_world(
        self,
        rect: tuple[int, int, int, int],
        num_vehicles: int,
        num_pedestrians: int,
    ) -> int:
        inner = draw_titled_section(
            self.surface,
            "WORLD",
            rect,
            self.font_title,
            self.font_body,
        )
        label_x = inner.x + 4
        number_x = inner.right - 4
        rows = (
            ("vehicles    :", num_vehicles),
            ("pedestrians :", num_pedestrians),
        )
        for index, (label, number) in enumerate(rows):
            row_y = inner.y + 12 + index * 28
            draw_label(self.surface, label, (label_x, row_y), self.font_mono, TEXT_DIM)
            number_text = f"{number:2d}"
            number_w = self.font_mono.size(number_text)[0]
            draw_label(
                self.surface,
                number_text,
                (number_x - number_w, row_y),
                self.font_mono,
                TEXT_PRIMARY,
            )
        return rect[1] + rect[3]


def _to_float(value: Any) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(converted):
        return 0.0
    return converted


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


if __name__ == "__main__":
    pygame.init()
    preview = pygame.Surface((280, 900))
    panel = LeftPanel(preview)
    panel.render(
        {
            "control": {"throttle": 0.42, "brake": 0.08, "steer": -0.36},
            "speed_kmh": 47.8,
            "speed_limit": 60.0,
            "num_vehicles": 27,
            "num_pedestrians": 8,
        }
    )
    pygame.image.save(preview, "left_panel_preview.png")
    pygame.quit()
