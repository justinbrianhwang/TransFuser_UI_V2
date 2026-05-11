"""
Main pygame window shell for the TransFuser-on-CARLA UI.

Owns the display surface, fonts, and panel framing. Panel content is drawn by
other modules into the subsurfaces returned by `MainWindow.panel_surface(rect)`.
"""

# stdlib
from typing import Tuple

# third-party
import pygame

# local
from app.config import (
    WINDOW_W,
    WINDOW_H,
    LEFT_RECT,
    CENTER_RECT,
    RIGHT_TOP_RECT,
    RIGHT_BOT_RECT,
    BG_COLOR,
    PANEL_BG,
    PANEL_BORDER,
    TEXT_DIM,
)


# Font sizes (px). Names map to typical roles in the UI.
FONT_TITLE_SIZE = 22
FONT_BODY_SIZE = 15
FONT_MONO_SIZE = 14

# Comma-separated font candidates for SysFont. SDL/pygame picks the first that
# resolves, falling back to the default if none match.
_PROPORTIONAL_FONT_CANDIDATES = "segoeui,arial,helvetica,dejavusans"
_MONO_FONT_CANDIDATES = "consolas,couriernew,dejavusansmono,monospace"


class MainWindow:
    """Owns the pygame display, fonts, and panel framing."""

    def __init__(self, caption: str = "TransFuser × CARLA Live") -> None:
        pygame.init()
        pygame.display.set_caption(caption)
        self._surface: pygame.Surface = pygame.display.set_mode((WINDOW_W, WINDOW_H))

        # Fonts: title (proportional, bold), body (proportional), mono (fixed).
        self.font_title: pygame.font.Font = pygame.font.SysFont(
            _PROPORTIONAL_FONT_CANDIDATES, FONT_TITLE_SIZE, bold=True
        )
        self.font_body: pygame.font.Font = pygame.font.SysFont(
            _PROPORTIONAL_FONT_CANDIDATES, FONT_BODY_SIZE
        )
        self.font_mono: pygame.font.Font = pygame.font.SysFont(
            _MONO_FONT_CANDIDATES, FONT_MONO_SIZE
        )

        # Cache the panel rects we manage so clear_panels / panel_surface stay
        # in sync without callers passing them around.
        self._panel_rects: Tuple[Tuple[int, int, int, int], ...] = (
            LEFT_RECT,
            CENTER_RECT,
            RIGHT_TOP_RECT,
            RIGHT_BOT_RECT,
        )

        # Initial paint.
        self._surface.fill(BG_COLOR)
        self._draw_panel_frames()

    # ------------------------------------------------------------------
    # Public surface accessors
    # ------------------------------------------------------------------
    @property
    def surface(self) -> pygame.Surface:
        """The main pygame display surface."""
        return self._surface

    def panel_surface(self, rect: Tuple[int, int, int, int]) -> pygame.Surface:
        """
        Return a subsurface for one of the four panels with a 1-px inset so
        panel rendering can't overwrite the border. Pass one of LEFT_RECT,
        CENTER_RECT, RIGHT_TOP_RECT, RIGHT_BOT_RECT.
        """
        x, y, w, h = rect
        inset = pygame.Rect(x + 1, y + 1, max(0, w - 2), max(0, h - 2))
        return self._surface.subsurface(inset)

    # ------------------------------------------------------------------
    # Frame / panel drawing
    # ------------------------------------------------------------------
    def _draw_panel_frames(self) -> None:
        """Fill each panel rect with PANEL_BG and stroke a 1-px border."""
        for rect in self._panel_rects:
            pygame.draw.rect(self._surface, PANEL_BG, rect)
            pygame.draw.rect(self._surface, PANEL_BORDER, rect, 1)

    def clear_panels(self) -> None:
        """Re-fill the four panel interiors with PANEL_BG (preserves borders)."""
        for x, y, w, h in self._panel_rects:
            inner = pygame.Rect(x + 1, y + 1, max(0, w - 2), max(0, h - 2))
            pygame.draw.rect(self._surface, PANEL_BG, inner)

    # ------------------------------------------------------------------
    # Status / events / flip
    # ------------------------------------------------------------------
    def blit_status_bar(self, text: str, fps: float) -> None:
        """
        Draw a thin status strip along the bottom of LEFT_RECT showing a short
        status string on the left and engine FPS right-aligned.
        """
        lx, ly, lw, lh = LEFT_RECT
        strip_h = self.font_mono.get_height() + 6
        strip_rect = pygame.Rect(lx + 1, ly + lh - strip_h - 1, lw - 2, strip_h)

        # Slightly darker than PANEL_BG so the strip reads as separate.
        pygame.draw.rect(self._surface, BG_COLOR, strip_rect)

        # Status text (left).
        status_surf = self.font_mono.render(text, True, TEXT_DIM)
        self._surface.blit(
            status_surf,
            (strip_rect.x + 6, strip_rect.y + (strip_h - status_surf.get_height()) // 2),
        )

        # FPS (right-aligned).
        fps_surf = self.font_mono.render(f"{fps:5.1f} FPS", True, TEXT_DIM)
        self._surface.blit(
            fps_surf,
            (
                strip_rect.right - fps_surf.get_width() - 6,
                strip_rect.y + (strip_h - fps_surf.get_height()) // 2,
            ),
        )

    def pump_events(self) -> bool:
        """
        Pump the pygame event queue. Returns False if the user requested quit
        (window close or ESC), True otherwise.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def flip(self) -> None:
        """Swap the back buffer to the screen."""
        pygame.display.flip()

    def quit(self) -> None:
        """Tear down pygame."""
        pygame.quit()


# ---------------------------------------------------------------------------
# Sanity-check entry point: draw the empty grid and wait for ESC/Q.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    win = MainWindow()
    clock = pygame.time.Clock()

    running = True
    while running:
        running = win.pump_events()
        # Also accept 'Q' as quit in standalone preview mode.
        keys = pygame.key.get_pressed()
        if keys[pygame.K_q]:
            running = False

        win.blit_status_bar("layout preview — ESC/Q to quit", clock.get_fps())
        win.flip()
        clock.tick(30)

    win.quit()
