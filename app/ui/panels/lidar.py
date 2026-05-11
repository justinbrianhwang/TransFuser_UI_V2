"""
LiDAR Bird's Eye View (BEV) panel for the TransFuser UI.

Renders a 32x32m top-down projection of the LiDAR point cloud, centered on the
ego vehicle. Points are colored by height (above/below ground).
"""

# stdlib
import os
import sys
from typing import Optional

# third-party
import numpy as np
import pygame

# Add project root to path if running as a script
if __name__ == "__main__" and __package__ is None:
    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    )

# local
from app import config
from app.ui import widgets


class LidarPanel:
    """
    Renders the TransFuser LiDAR point cloud as a top-down BEV image.
    The point cloud is expected to be an Nx4 numpy array [x, y, z, intensity]
    in the CARLA ego frame (x forward, y left, z up).
    """

    def __init__(self, surface: pygame.Surface) -> None:
        """Initialize the LiDAR panel with a destination surface."""
        if not pygame.font.get_init():
            pygame.font.init()
            
        self.surface = surface
        self.font_title = pygame.font.SysFont("consolas,monospace", 15, bold=True)
        self.font_body = pygame.font.SysFont("consolas,monospace", 18)

    def render(self, state: dict) -> None:
        """
        Produce and blit the LiDAR BEV visualization.
        
        Args:
            state: Global UI state dictionary containing 'lidar' (Nx4 array).
        """
        # 1. Clear background
        self.surface.fill(config.PANEL_BG)

        # 2. Draw titled section and get inner rect
        inner_rect = widgets.draw_titled_section(
            self.surface,
            "LIDAR  BEV  (32x32m)",
            self.surface.get_rect(),
            self.font_title,
            self.font_body,
        )

        lidar = state.get("lidar")
        if lidar is None or len(lidar) == 0:
            # Draw 'NO LIDAR' centered in the panel
            font = pygame.font.SysFont("consolas,monospace", 24, bold=True)
            text = font.render("NO LIDAR", True, config.TEXT_DIM)
            text_rect = text.get_rect(center=inner_rect.center)
            self.surface.blit(text, text_rect)
            return

        # 3. Generate BEV Image
        # Parameters from config
        res = config.LIDAR_BEV_RES
        ppm = config.LIDAR_BEV_PIXELS_PER_M
        z_split = config.LIDAR_BEV_Z_SPLIT
        
        # Grid bounds for centering the ego at (0,0) in the 256x256 image.
        # Although config.LIDAR_BEV_Y_RANGE is (-32, 0), we use (-16, 16) for
        # the UI display to keep the ego at the center of the 32x32m viewport.
        x_min, x_max = -16.0, 16.0
        y_min, y_max = -16.0, 16.0

        # Vectorized projection
        points = lidar.copy()
        px = points[:, 0]
        py = points[:, 1]
        pz = points[:, 2]

        # Map to pixel coordinates
        # Recipe: pixel = (coord - min) * ppm
        ix = ((px - x_min) * ppm).astype(np.int32)
        iy = ((py - y_min) * ppm).astype(np.int32)

        # Filter points within bounds
        valid = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        ix = ix[valid]
        iy = iy[valid]
        pz = pz[valid]

        # Create BEV image (HxWx3)
        # Empty cells: config.BG_COLOR (12, 14, 18)
        bev_img = np.full((res, res, 3), config.BG_COLOR, dtype=np.uint8)

        # Separate points by height
        below_mask = pz <= z_split
        above_mask = pz > z_split

        # Fill ground (below split): (40, 60, 90)
        # Note: iy is row (vertical), ix is col (horizontal)
        # We use a 90-deg rotated layout where Forward (x) is Right.
        bev_img[iy[below_mask], ix[below_mask]] = (40, 60, 90)
        
        # Fill above-ground (cars, etc): (235, 240, 248)
        bev_img[iy[above_mask], ix[above_mask]] = (235, 240, 248)

        # 4. Blit BEV image to panel
        widgets.draw_image_into(self.surface, bev_img, inner_rect, source="rgb")

        # 5. Mark Ego at center
        # We find the actual destination rect of the image to place the marker.
        img_dst = self._fitted_image_rect(bev_img, inner_rect)
        cx, cy = img_dst.center
        
        # Triangle pointing forward (+x in ego frame).
        # In our mapping: x is horizontal (Right), y is vertical (Down).
        # So forward (+x) is Right.
        size = 6
        ego_poly = [
            (cx + size, cy),          # Tip (Forward)
            (cx - size, cy - size),   # Back-Right (Right in ego frame is -y, which is Up in image)
            (cx - size, cy + size),   # Back-Left (Left in ego frame is +y, which is Down in image)
        ]
        pygame.draw.polygon(self.surface, config.ACCENT_THROTTLE, ego_poly)

    def _fitted_image_rect(self, image: np.ndarray, dst: pygame.Rect) -> pygame.Rect:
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


if __name__ == "__main__":
    # Synthesis of fake point cloud for preview
    pygame.init()
    
    # 520x450 is the RIGHT_TOP_RECT size from config
    surface = pygame.Surface((520, 450))
    panel = LidarPanel(surface)
    
    # Create fake points
    num_points = 50000
    lidar_data = np.zeros((num_points, 4), dtype=np.float32)
    
    # Ground noise
    lidar_data[:40000, 0] = np.random.uniform(-16, 16, 40000) # x
    lidar_data[:40000, 1] = np.random.uniform(-16, 16, 40000) # y
    lidar_data[:40000, 2] = -2.4 + np.random.normal(0, 0.05, 40000) # z
    
    # A few 'cars' (rectangular boxes)
    def add_car(start_idx, x_range, y_range, z_range):
        n = 2000
        lidar_data[start_idx:start_idx+n, 0] = np.random.uniform(*x_range, n)
        lidar_data[start_idx:start_idx+n, 1] = np.random.uniform(*y_range, n)
        lidar_data[start_idx:start_idx+n, 2] = np.random.uniform(*z_range, n)
        return start_idx + n

    idx = 40000
    idx = add_car(idx, (6, 10), (-2, 2), (-2.0, 0.0))  # Car in front
    idx = add_car(idx, (-12, -8), (4, 8), (-2.0, 0.0)) # Car behind-left
    idx = add_car(idx, (2, 5), (-10, -6), (-2.0, 0.0)) # Car right
    
    panel.render({"lidar": lidar_data})
    
    save_path = "lidar_panel_preview.png"
    pygame.image.save(surface, save_path)
    pygame.quit()
    
    print(f"LidarPanel implemented in app/ui/panels/lidar.py")
    print(f"Rendered synthetic preview to {save_path}")
    print(f"Point cloud: {num_points} points, vectorized processing.")
