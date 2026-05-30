"""
Stage 3: Feature Extraction
SA Banknote Recognition System

Techniques compared:
  1. HOG  – Histogram of Oriented Gradients
  2. LBP  – Local Binary Patterns
  3. ORB  – Oriented FAST and Rotated BRIEF (keypoint-based)
  4. Colour Histogram
  5. Gabor Filter Bank responses
  6. DCT  – Discrete Cosine Transform coefficients
"""

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, Tuple
import scipy.fft as fft


class BanknoteFeatureExtractor:

    TARGET_SIZE: Tuple[int, int] = (400, 200)

    # ------------------------------------------------------------------ #
    #  1. HOG                                                             #
    # ------------------------------------------------------------------ #

    def extract_hog(self, image: np.ndarray,
                    orientations: int = 9,
                    pixels_per_cell: Tuple = (8, 8),
                    cells_per_block: Tuple = (2, 2)) -> Tuple[np.ndarray, np.ndarray]:
        """
        HOG captures shape and edge structure.
        Robust to illumination changes; captures structural layout of the note.
        """
        gray = self._to_gray_resized(image)
        features, hog_image = hog(
            gray,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            visualize=True,
            feature_vector=True,
        )
        return features.astype(np.float32), hog_image

    # ------------------------------------------------------------------ #
    #  2. LBP                                                             #
    # ------------------------------------------------------------------ #

    def extract_lbp(self, image: np.ndarray,
                    radius: int = 3,
                    n_points: int = 24,
                    n_bins: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """
        LBP captures local texture patterns – effective for identifying
        security printing textures unique to each denomination.
        """
        gray = self._to_gray_resized(image)
        lbp_image = local_binary_pattern(gray, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp_image.ravel(),
                               bins=n_bins,
                               range=(0, n_points + 2),
                               density=True)
        return hist.astype(np.float32), lbp_image

    # ------------------------------------------------------------------ #
    #  3. ORB keypoints                                                   #
    # ------------------------------------------------------------------ #

    def extract_orb(self, image: np.ndarray,
                    n_features: int = 500) -> Tuple[np.ndarray, np.ndarray]:
        """
        ORB is rotation- and scale-invariant, matching the project requirement
        that features be invariant to orientation and scale.
        """
        gray = self._to_gray_resized(image)
        orb = cv2.ORB_create(nfeatures=n_features)
        keypoints, descriptors = orb.detectAndCompute(gray, None)

        kp_image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawKeypoints(gray, keypoints, kp_image,
                          color=(0, 255, 0),
                          flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        if descriptors is None:
            descriptors = np.zeros((1, 32), dtype=np.uint8)

        # Flatten to fixed-size vector via mean/std pooling
        flat = np.concatenate([
            descriptors.mean(axis=0),
            descriptors.std(axis=0),
        ]).astype(np.float32)
        return flat, kp_image

    # ------------------------------------------------------------------ #
    #  4. Colour histogram                                                #
    # ------------------------------------------------------------------ #

    def extract_colour_histogram(self, image: np.ndarray,
                                  bins: int = 32) -> Tuple[np.ndarray, np.ndarray]:
        """
        Colour histogram in HSV space.
        SA notes have strong denomination-specific colour palettes.
        """
        resized = cv2.resize(image, self.TARGET_SIZE)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        h_hist = cv2.calcHist([hsv], [0], None, [bins], [0, 180])
        s_hist = cv2.calcHist([hsv], [1], None, [bins], [0, 256])
        v_hist = cv2.calcHist([hsv], [2], None, [bins], [0, 256])

        cv2.normalize(h_hist, h_hist)
        cv2.normalize(s_hist, s_hist)
        cv2.normalize(v_hist, v_hist)

        feat = np.concatenate([h_hist, s_hist, v_hist]).flatten().astype(np.float32)

        # Visualisation
        fig, axes = plt.subplots(1, 3, figsize=(12, 3))
        fig.patch.set_facecolor('#0d1117')
        for ax, hist, label, colour in zip(
                axes, [h_hist, s_hist, v_hist], ['Hue', 'Saturation', 'Value'],
                ['#ff6b6b', '#4ecdc4', '#ffe66d']):
            ax.bar(range(bins), hist.flatten(), color=colour, alpha=0.8)
            ax.set_title(label, color='white', fontsize=11)
            ax.set_facecolor('#161b22')
            ax.tick_params(colors='white')

        plt.tight_layout()
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
        plt.close(fig)
        hist_img = cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)
        return feat, hist_img

    # ------------------------------------------------------------------ #
    #  5. Gabor filter bank                                               #
    # ------------------------------------------------------------------ #

    def extract_gabor(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Gabor filters model the human visual cortex's response.
        Excellent at capturing oriented texture (guilloché patterns on SA notes).
        """
        gray = self._to_gray_resized(image).astype(np.float32) / 255.0
        features = []
        gabor_responses = []

        for theta in np.linspace(0, np.pi, 8, endpoint=False):
            for freq in [0.1, 0.2, 0.3]:
                kernel = cv2.getGaborKernel(
                    (21, 21), sigma=4.0, theta=theta,
                    lambd=1.0/freq, gamma=0.5, psi=0, ktype=cv2.CV_32F
                )
                filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)
                features.extend([filtered.mean(), filtered.std()])
                gabor_responses.append(filtered)

        # Tile responses for visualisation
        n = len(gabor_responses)
        cols = 8
        rows = (n + cols - 1) // cols
        h_, w_ = gabor_responses[0].shape
        canvas = np.zeros((rows * h_, cols * w_), dtype=np.float32)
        for idx, resp in enumerate(gabor_responses):
            r, c = divmod(idx, cols)
            norm = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX)
            canvas[r*h_:(r+1)*h_, c*w_:(c+1)*w_] = norm

        return np.array(features, dtype=np.float32), canvas.astype(np.uint8)

    # ------------------------------------------------------------------ #
    #  6. DCT coefficients                                                #
    # ------------------------------------------------------------------ #

    def extract_dct(self, image: np.ndarray,
                    n_coeffs: int = 128) -> Tuple[np.ndarray, np.ndarray]:
        """
        Low-frequency DCT coefficients form a compact frequency-domain fingerprint.
        Scale-invariant by design.
        """
        gray = self._to_gray_resized(image).astype(np.float64)
        dct_2d = fft.dctn(gray, norm='ortho')
        dct_log = np.log1p(np.abs(dct_2d))
        dct_vis = cv2.normalize(dct_log, None, 0, 255,
                                cv2.NORM_MINMAX).astype(np.uint8)
        # Take top-left n_coeffs coefficients as feature vector
        zigzag_flat = dct_2d.flatten()[:n_coeffs]
        return zigzag_flat.astype(np.float32), dct_vis

    # ------------------------------------------------------------------ #
    #  Combined descriptor                                                #
    # ------------------------------------------------------------------ #

    def extract_combined(self, image: np.ndarray) -> np.ndarray:
        """
        Concatenate HOG + LBP + colour histogram + Gabor features into
        a single descriptor vector used for classification.
        """
        hog_feat, _ = self.extract_hog(image)
        lbp_feat, _ = self.extract_lbp(image)
        col_feat, _ = self.extract_colour_histogram(image)
        gab_feat, _ = self.extract_gabor(image)

        combined = np.concatenate([hog_feat, lbp_feat, col_feat, gab_feat])
        # L2 normalise
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined /= norm
        return combined.astype(np.float32)

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _to_gray_resized(self, image: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image, self.TARGET_SIZE)
        if len(resized.shape) == 3:
            return cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        return resized

    def compare_features(self, image: np.ndarray,
                         save_path: str = None) -> np.ndarray:
        """Build a multi-panel visualisation of all feature types."""
        hog_feat, hog_img  = self.extract_hog(image)
        lbp_feat, lbp_img  = self.extract_lbp(image)
        orb_feat, orb_img  = self.extract_orb(image)
        col_feat, col_img  = self.extract_colour_histogram(image)
        gab_feat, gab_img  = self.extract_gabor(image)
        dct_feat, dct_img  = self.extract_dct(image)

        panels = {
            f"HOG  ({len(hog_feat)} dims)":    hog_img,
            f"LBP  ({len(lbp_feat)} dims)":    lbp_img,
            f"ORB  ({len(orb_feat)} dims)":    cv2.cvtColor(orb_img, cv2.COLOR_BGR2GRAY),
            f"Gabor ({len(gab_feat)} dims)":   gab_img,
            f"DCT  ({len(dct_feat)} dims)":    dct_img,
        }

        fig, axes = plt.subplots(1, 5, figsize=(22, 5))
        fig.suptitle("Feature Extraction Comparison", fontsize=16, fontweight='bold')
        fig.patch.set_facecolor('#0d1117')

        for ax, (title, img) in zip(axes, panels.items()):
            ax.imshow(img, cmap='inferno')
            ax.set_title(title, color='#e6edf3', fontsize=10, pad=6)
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
