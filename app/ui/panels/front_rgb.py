"""Panel displaying the front-facing RGB camera view for TransFuser."""

# stdlib
import os
import sys
from typing import Dict, Optional

# third-party
import numpy as np
import pygame

# To allow running this file directly as a script for preview generation
if __name__ == "__main__" and __package__ is None:
    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    )

# local
from app.config import (
    PANEL_BG,
    ACCENT_THROTTLE,
    ACCENT_BRAKE,
)
from app.ui.widgets import draw_titled_section, draw_image_into


class FrontRgbPanel:
    """
    Panel for rendering the ego's first-person front-facing RGB camera.
    This is the primary input to the TransFuser model.
    """

    def __init__(self, surface: pygame.Surface) -> None:
        """Initialize the panel with a target surface and fonts."""
        if not pygame.font.get_init():
            pygame.font.init()
        self.surface = surface
        self.font_title = pygame.font.SysFont("consolas,monospace", 15, bold=True)
        self.font_body = pygame.font.SysFont("consolas,monospace", 18)

    def render(self, state: Dict) -> None:
        """
        Render the front RGB camera view and a status indicator.

        Args:
            state: Dictionary containing 'rgb_front' (BGR numpy array) 
                   and optional 'rgb_front_age_s' (float).
        """
        self.surface.fill(PANEL_BG)
        width, height = self.surface.get_size()

        # 1. Title section
        rect = (0, 0, width, height)
        inner_rect = draw_titled_section(
            self.surface,
            "FRONT  RGB  (model input)",
            rect,
            self.font_title,
            self.font_body,
        )

        # 2. Draw the image (BGR from CARLA sensor)
        rgb_front = state.get("rgb_front")
        draw_image_into(self.surface, rgb_front, inner_rect, source="bgr")

        # 3. Indicator dot overlay (only if signal exists)
        if rgb_front is not None:
            age_s = state.get("rgb_front_age_s", 0.0)
            
            # Color logic: bright green if fresh, dim red if stale (>0.2s)
            if age_s <= 0.2:
                color = ACCENT_THROTTLE  # Bright green
            else:
                # Dim red: roughly half intensity of ACCENT_BRAKE
                color = (ACCENT_BRAKE[0] // 2, ACCENT_BRAKE[1] // 2, ACCENT_BRAKE[2] // 2)

            # Re-calculate image placement to position the dot in the top-right corner
            src_h, src_w = rgb_front.shape[:2]
            dst_w, dst_h = inner_rect.w, inner_rect.h
            
            if src_w > 0 and src_h > 0:
                scale = min(dst_w / src_w, dst_h / src_h)
                new_w = int(round(src_w * scale))
                new_h = int(round(src_h * scale))
                
                blit_x = inner_rect.x + (dst_w - new_w) // 2
                blit_y = inner_rect.y + (dst_h - new_h) // 2
                
                # Dot center: 10 pixels from the top-right of the actual image
                dot_center = (blit_x + new_w - 10, blit_y + 10)
                pygame.draw.circle(self.surface, color, dot_center, 3)  # 6px diameter


if __name__ == "__main__":
    # Preview generation
    pygame.init()
    
    # 520x450 as requested for RIGHT_TOP_RECT / RIGHT_BOT_RECT
    preview_surface = pygame.Surface((520, 450))
    panel = FrontRgbPanel(preview_surface)
    
    # Procedurally generate a 'road horizon' image (960x480 BGR)
    img = np.zeros((480, 960, 3), dtype=np.uint8)
    
    # Sky (Top half) - Light Blue in BGR
    img[:240, :] = [235, 206, 135] 
    
    # Ground (Bottom half) - Dark Gray gradient
    for i in range(240):
        val = 30 + i // 4
        img[240 + i, :] = [val, val, val]
        
    # Fake lane line (Center)
    for i in range(240):
        y = 240 + i
        # Perspective widening
        w = 2 + i // 15
        img[y, 480 - w : 480 + w] = [200, 200, 200]
        
    # State with fresh frame
    test_state = {
        "rgb_front": img,
        "rgb_front_age_s": 0.05
    }
    
    panel.render(test_state)
    pygame.image.save(preview_surface, "front_rgb_panel_preview.png")
    
    print("FrontRgbPanel implementation complete.")
    print("Preview generated: front_rgb_panel_preview.png (520x450)")
    print("Logic: BGR source, aspect-preserved blit, age-based status dot.")
