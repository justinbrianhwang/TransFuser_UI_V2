"""
Shared drawing helpers used by multiple panels in the TransFuser UI.

All helpers are stateless and operate on a pygame.Surface passed by the caller.
"""

# stdlib
from typing import Optional, Tuple

# third-party
import numpy as np
import pygame

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except Exception:  # pragma: no cover - cv2 is in requirements but be defensive
    _HAS_CV2 = False

# local
from app.config import (
    PANEL_BORDER,
    PANEL_BG,
    TEXT_PRIMARY,
    TEXT_DIM,
)


# Letterbox fill for image regions when the source aspect ratio doesn't match
# the destination rect. Slightly darker than PANEL_BG to read as "no signal".
_LETTERBOX_COLOR = (8, 10, 12)


def draw_label(
    surface: pygame.Surface,
    text: str,
    pos: Tuple[int, int],
    font: pygame.font.Font,
    color: Tuple[int, int, int],
) -> pygame.Rect:
    """Render `text` with `font`/`color` at `pos` (top-left). Returns the blit rect."""
    rendered = font.render(text, True, color)
    return surface.blit(rendered, pos)


def draw_titled_section(
    surface: pygame.Surface,
    title: str,
    rect: Tuple[int, int, int, int],
    font_title: pygame.font.Font,
    font_body: pygame.font.Font,  # kept in signature for caller convenience
) -> pygame.Rect:
    """
    Draw an 8-px tall accent strip + title at the top of `rect`.
    Returns the inner content rect (rect minus header band).
    """
    x, y, w, h = rect
    accent_h = 8
    header_h = accent_h + font_title.get_height() + 6  # accent + text + padding

    # Accent strip.
    pygame.draw.rect(surface, PANEL_BORDER, (x, y, w, accent_h))

    # Title text just below the accent strip.
    title_surf = font_title.render(title, True, TEXT_PRIMARY)
    surface.blit(title_surf, (x + 8, y + accent_h + 2))

    inner = pygame.Rect(x, y + header_h, w, h - header_h)
    return inner


def draw_horizontal_bar(
    surface: pygame.Surface,
    rect: Tuple[int, int, int, int],
    value_0_to_1: float,
    color: Tuple[int, int, int],
    bg: Tuple[int, int, int] = PANEL_BORDER,
    label: Optional[str] = None,
    font: Optional[pygame.font.Font] = None,
) -> None:
    """
    Render a horizontal fill bar inside `rect`.

    If `label` is supplied (and `font` provided), it's drawn above the bar in
    TEXT_DIM and the bar is drawn in the remaining space below it.
    `value_0_to_1` is clamped into [0, 1].
    """
    v = max(0.0, min(1.0, float(value_0_to_1)))
    x, y, w, h = rect

    bar_x, bar_y, bar_w, bar_h = x, y, w, h
    if label is not None and font is not None:
        label_surf = font.render(label, True, TEXT_DIM)
        surface.blit(label_surf, (x, y))
        lh = label_surf.get_height() + 2
        bar_y = y + lh
        bar_h = max(1, h - lh)

    # Background track.
    pygame.draw.rect(surface, bg, (bar_x, bar_y, bar_w, bar_h))
    # Fill.
    fill_w = int(round(bar_w * v))
    if fill_w > 0:
        pygame.draw.rect(surface, color, (bar_x, bar_y, fill_w, bar_h))


def _resize_to_fit(
    img_rgb: np.ndarray, dst_w: int, dst_h: int
) -> Tuple[np.ndarray, int, int]:
    """Resize `img_rgb` to fit inside (dst_w, dst_h) preserving aspect ratio."""
    src_h, src_w = img_rgb.shape[:2]
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        return img_rgb, src_w, src_h
    scale = min(dst_w / src_w, dst_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    if _HAS_CV2:
        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        # pygame fallback: build a surface and smoothscale.
        tmp_surf = pygame.image.frombuffer(
            np.ascontiguousarray(img_rgb).tobytes(), (src_w, src_h), "RGB"
        )
        scaled = pygame.transform.smoothscale(tmp_surf, (new_w, new_h))
        # Convert back to ndarray for a uniform return type.
        resized = np.frombuffer(
            pygame.image.tostring(scaled, "RGB"), dtype=np.uint8
        ).reshape((new_h, new_w, 3))
    return resized, new_w, new_h


def draw_image_into(
    surface: pygame.Surface,
    image_bgr_or_rgb: Optional[np.ndarray],
    rect: Tuple[int, int, int, int],
    *,
    source: str = "bgr",
) -> None:
    """
    Blit an HxWx3 uint8 image into `rect`, letterboxed and aspect-preserved.

    `source` is either 'bgr' or 'rgb'; if 'bgr' the channels are swapped before
    blit. Passing None draws a "NO SIGNAL" placeholder instead.
    """
    x, y, w, h = rect
    # Letterbox background.
    pygame.draw.rect(surface, _LETTERBOX_COLOR, (x, y, w, h))

    if image_bgr_or_rgb is None:
        # "NO SIGNAL" placeholder.
        font = pygame.font.SysFont("consolas,monospace", 16, bold=True)
        msg = font.render("NO SIGNAL", True, TEXT_DIM)
        surface.blit(
            msg,
            (x + (w - msg.get_width()) // 2, y + (h - msg.get_height()) // 2),
        )
        return

    img = image_bgr_or_rgb
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        # Bad shape — fall back to placeholder rather than crashing the UI.
        font = pygame.font.SysFont("consolas,monospace", 14, bold=True)
        msg = font.render("BAD FRAME", True, TEXT_DIM)
        surface.blit(
            msg,
            (x + (w - msg.get_width()) // 2, y + (h - msg.get_height()) // 2),
        )
        return

    if source == "bgr":
        img_rgb = img[:, :, ::-1]
    else:
        img_rgb = img

    resized, new_w, new_h = _resize_to_fit(img_rgb, w, h)
    resized = np.ascontiguousarray(resized)
    img_surf = pygame.image.frombuffer(resized.tobytes(), (new_w, new_h), "RGB")

    blit_x = x + (w - new_w) // 2
    blit_y = y + (h - new_h) // 2
    surface.blit(img_surf, (blit_x, blit_y))
