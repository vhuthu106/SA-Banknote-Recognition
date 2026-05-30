"""
Stage 1: Bank Note Image Preprocessing and Enhancement
SA Banknote Recognition System
"""

import cv2
import numpy as np
from skimage import exposure, restoration
from skimage.filters import unsharp_mask
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os


class BanknotePreprocessor:
    """
    Implements multiple preprocessing techniques for SA banknote images.
    Compares: Histogram Equalization, CLAHE, Gaussian Denoising, 
              Bilateral Filter, Unsharp Masking, Gamma Correction.
    """

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    #  Core enhancement methods                                           #
    # ------------------------------------------------------------------ #

    def histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """Global histogram equalization – improves overall contrast."""
        if len(image.shape) == 3:
            yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
            yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
        return cv2.equalizeHist(image)

    def clahe_enhancement(self, image: np.ndarray,
                          clip_limit: float = 2.0,
                          tile_size: tuple = (8, 8)) -> np.ndarray:
        """
        Contrast Limited Adaptive Histogram Equalization.
        Avoids over-amplification of noise in uniform regions.
        """
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return clahe.apply(image)

    def gaussian_denoising(self, image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """Gaussian blur for noise reduction."""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    def bilateral_filter(self, image: np.ndarray,
                         d: int = 9, sigma_color: float = 75,
                         sigma_space: float = 75) -> np.ndarray:
        """
        Bilateral filter – removes noise while preserving edges.
        Critical for keeping fine banknote security features intact.
        """
        return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

    def unsharp_masking(self, image: np.ndarray,
                        radius: float = 2.0, amount: float = 1.5) -> np.ndarray:
        """Unsharp masking to enhance fine details (serial numbers, micro-print)."""
        if len(image.shape) == 3:
            channels = [unsharp_mask(image[:, :, c], radius=radius,
                                     amount=amount, preserve_range=True).astype(np.uint8)
                        for c in range(3)]
            return np.stack(channels, axis=2)
        return unsharp_mask(image, radius=radius, amount=amount,
                            preserve_range=True).astype(np.uint8)

    def gamma_correction(self, image: np.ndarray, gamma: float = 1.5) -> np.ndarray:
        """Power-law (gamma) transformation for brightness adjustment."""
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255
                          for i in range(256)], dtype=np.uint8)
        if len(image.shape) == 3:
            return cv2.LUT(image, table)
        return cv2.LUT(image, table)

    def nlm_denoising(self, image: np.ndarray) -> np.ndarray:
        """Non-Local Means denoising – strong noise suppression."""
        if len(image.shape) == 3:
            return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)

    # ------------------------------------------------------------------ #
    #  Orientation normalisation                                          #
    # ------------------------------------------------------------------ #

    def correct_rotation(self, image: np.ndarray) -> tuple:
        """
        Detect dominant edge orientation (Hough lines) and 
        deskew the banknote to 0°.
        Returns (corrected_image, angle_degrees).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
        if lines is None:
            return image, 0.0

        angles = []
        for rho, theta in lines[:, 0]:
            angle = np.degrees(theta) - 90
            if -45 <= angle <= 45:
                angles.append(angle)

        if not angles:
            return image, 0.0

        median_angle = float(np.median(angles))
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        return rotated, median_angle

    # ------------------------------------------------------------------ #
    #  Full pipeline                                                      #
    # ------------------------------------------------------------------ #

    def preprocess(self, image: np.ndarray,
                   method: str = "clahe") -> np.ndarray:
        """
        Apply a named preprocessing pipeline.
        method ∈ {'clahe','hist_eq','bilateral','unsharp','gamma','nlm'}
        """
        # Step 1: resize to standard dimensions
        image = cv2.resize(image, (800, 400))

        # Step 2: denoise first (before enhancement)
        denoised = self.bilateral_filter(image)

        # Step 3: chosen enhancement
        dispatch = {
            "clahe":     lambda i: self.clahe_enhancement(i),
            "hist_eq":   lambda i: self.histogram_equalization(i),
            "bilateral": lambda i: self.bilateral_filter(i),
            "unsharp":   lambda i: self.unsharp_masking(i),
            "gamma":     lambda i: self.gamma_correction(i),
            "nlm":       lambda i: self.nlm_denoising(i),
        }
        enhanced = dispatch.get(method, dispatch["clahe"])(denoised)
        return enhanced

    # ------------------------------------------------------------------ #
    #  Visualisation                                                      #
    # ------------------------------------------------------------------ #

    def compare_methods(self, image: np.ndarray,
                        save_path: str = None) -> np.ndarray:
        """
        Generate a side-by-side comparison figure of all preprocessing methods.
        Returns the comparison image as a numpy array.
        """
        image = cv2.resize(image, (800, 400))
        methods = {
            "Original":           image,
            "Hist. Equalisation": self.histogram_equalization(image),
            "CLAHE":              self.clahe_enhancement(image),
            "Bilateral Filter":   self.bilateral_filter(image),
            "Unsharp Masking":    self.unsharp_masking(image),
            "Gamma Correction":   self.gamma_correction(image),
        }

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("Preprocessing & Enhancement Comparison",
                     fontsize=18, fontweight='bold', y=1.01)
        fig.patch.set_facecolor('#1a1a2e')

        for ax, (title, img) in zip(axes.flatten(), methods.items()):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img
            ax.imshow(rgb, cmap='gray' if len(img.shape) == 2 else None)
            ax.set_title(title, color='white', fontsize=13, pad=8)
            ax.axis('off')
            for spine in ax.spines.values():
                spine.set_edgecolor('#e8c84a')
                spine.set_linewidth(2)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor='#1a1a2e')
        buf = self._fig_to_array(fig)
        plt.close(fig)
        return buf

    @staticmethod
    def _fig_to_array(fig) -> np.ndarray:
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        buf = buf.reshape(h, w, 4)
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
