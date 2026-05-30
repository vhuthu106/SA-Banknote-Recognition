"""
Stage 2: Bank Note Segmentation
SA Banknote Recognition System

Techniques compared:
  1. Otsu's Global Thresholding
  2. Adaptive Thresholding (Gaussian)
  3. GrabCut
  4. Watershed
  5. Canny Edge-based Contour Detection
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Tuple, Optional


class BanknoteSegmenter:

    # ------------------------------------------------------------------ #
    #  1. Otsu's thresholding                                             #
    # ------------------------------------------------------------------ #

    def otsu_segmentation(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blur, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        segmented = cv2.bitwise_and(image, image, mask=mask)
        return mask, segmented

    # ------------------------------------------------------------------ #
    #  2. Adaptive thresholding                                           #
    # ------------------------------------------------------------------ #

    def adaptive_segmentation(self, image: np.ndarray,
                               block_size: int = 51,
                               C: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = cv2.adaptiveThreshold(blur, 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block_size, C)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((7, 7), np.uint8), iterations=2)
        segmented = cv2.bitwise_and(image, image, mask=mask)
        return mask, segmented

    # ------------------------------------------------------------------ #
    #  3. GrabCut                                                         #
    # ------------------------------------------------------------------ #

    def grabcut_segmentation(self, image: np.ndarray,
                              margin: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        rect = (margin, margin, w - 2 * margin, h - 2 * margin)
        mask = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(image, mask, rect, bgd_model, fgd_model, 5,
                        cv2.GC_INIT_WITH_RECT)
            fg_mask = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
        except Exception:
            fg_mask = np.ones((h, w), np.uint8) * 255
        segmented = cv2.bitwise_and(image, image, mask=fg_mask)
        return fg_mask, segmented

    # ------------------------------------------------------------------ #
    #  4. Watershed                                                       #
    # ------------------------------------------------------------------ #

    def watershed_segmentation(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, thresh = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = np.ones((3, 3), np.uint8)
        opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform,
                                   0.5 * dist_transform.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        unknown = cv2.subtract(sure_bg, sure_fg)

        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0

        img_ws = image.copy()
        cv2.watershed(img_ws, markers)

        mask = np.zeros_like(gray)
        mask[markers > 1] = 255
        segmented = cv2.bitwise_and(image, image, mask=mask)
        return mask, segmented

    # ------------------------------------------------------------------ #
    #  5. Canny + contour                                                 #
    # ------------------------------------------------------------------ #

    def canny_contour_segmentation(self, image: np.ndarray,
                                    low: int = 50,
                                    high: int = 150) -> Tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, low, high)

        kernel = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=3)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        mask = np.zeros_like(gray)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            cv2.drawContours(mask, [largest], -1, 255, -1)

        segmented = cv2.bitwise_and(image, image, mask=mask)
        return mask, segmented

    # ------------------------------------------------------------------ #
    #  Colour-region ROI extraction                                       #
    # ------------------------------------------------------------------ #

    def extract_colour_regions(self, image: np.ndarray) -> dict:
        """
        Segment dominant colour bands in HSV space –
        useful for distinguishing SA note denominations by their primary colour.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        regions = {}

        colour_ranges = {
            "blue_R10":   ([100, 50, 50],  [130, 255, 255]),
            "red_R20":    ([0,   50, 50],  [10,  255, 255]),
            "green_R50":  ([35,  50, 50],  [85,  255, 255]),
            "orange_R100":([10,  100, 100],[25,  255, 255]),
            "purple_R200":([130, 50, 50],  [160, 255, 255]),
        }

        for name, (lo, hi) in colour_ranges.items():
            mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            regions[name] = {"mask": mask, "pixel_count": int(np.sum(mask > 0))}

        return regions

    # ------------------------------------------------------------------ #
    #  Best-method selector                                               #
    # ------------------------------------------------------------------ #

    def segment(self, image: np.ndarray,
                method: str = "canny") -> Tuple[np.ndarray, np.ndarray]:
        dispatch = {
            "otsu":      self.otsu_segmentation,
            "adaptive":  self.adaptive_segmentation,
            "grabcut":   self.grabcut_segmentation,
            "watershed": self.watershed_segmentation,
            "canny":     self.canny_contour_segmentation,
        }
        fn = dispatch.get(method, self.canny_contour_segmentation)
        return fn(image)

    # ------------------------------------------------------------------ #
    #  Comparison figure                                                  #
    # ------------------------------------------------------------------ #

    def compare_methods(self, image: np.ndarray,
                        save_path: Optional[str] = None) -> np.ndarray:
        methods = {
            "Original":            (None, image),
            "Otsu Threshold":      self.otsu_segmentation(image),
            "Adaptive Threshold":  self.adaptive_segmentation(image),
            "GrabCut":             self.grabcut_segmentation(image),
            "Watershed":           self.watershed_segmentation(image),
            "Canny + Contour":     self.canny_contour_segmentation(image),
        }

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("Segmentation Methods Comparison",
                     fontsize=18, fontweight='bold')
        fig.patch.set_facecolor('#0d1117')

        for ax, (title, result) in zip(axes.flatten(), methods.items()):
            if result[0] is None:
                disp = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                mask, seg = result
                disp = cv2.cvtColor(seg, cv2.COLOR_BGR2RGB)

            ax.imshow(disp)
            ax.set_title(title, color='#58a6ff', fontsize=12, pad=8)
            ax.axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor='#0d1117')
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
        plt.close(fig)
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
