"""
augmentation.py  –  drop this into banknote_recognition/src/
Call augment_dataset(dataset, n_augmented=15) before training.

Each unique image gets n_augmented synthetic variations using only
transforms a real note might undergo: perspective warp, blur, brightness,
noise, and mild rotation. No copies of augmented images are shared across
CV folds because we augment *after* the fold split (see usage note below).
"""

import cv2
import numpy as np
from typing import Dict, List


def augment_image(img: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Apply a random combination of realistic transforms to one image."""
    h, w = img.shape[:2]
    result = img.copy()

    # 1. Random rotation (-25° to +25°)
    angle = rng.uniform(-25, 25)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    result = cv2.warpAffine(result, M, (w, h),
                             borderMode=cv2.BORDER_REFLECT_101)

    # 2. Perspective warp (simulate held-at-an-angle photo)
    margin = int(min(w, h) * 0.06)
    pts_src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    offsets = rng.randint(-margin, margin, (4, 2)).astype(np.float32)
    pts_dst = pts_src + offsets
    M_p = cv2.getPerspectiveTransform(pts_src, pts_dst)
    result = cv2.warpPerspective(result, M_p, (w, h),
                                  borderMode=cv2.BORDER_REFLECT_101)

    # 3. Brightness & contrast jitter
    alpha = rng.uniform(0.75, 1.30)   # contrast
    beta  = rng.randint(-30, 30)      # brightness
    result = cv2.convertScaleAbs(result, alpha=alpha, beta=beta)

    # 4. Gaussian blur (simulate focus / motion)
    if rng.random() > 0.4:
        ksize = rng.choice([3, 5])
        result = cv2.GaussianBlur(result, (ksize, ksize), 0)

    # 5. Gaussian noise
    noise = rng.normal(0, rng.uniform(3, 12), result.shape).astype(np.int16)
    result = np.clip(result.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 6. Horizontal flip (back of note can appear either way)
    if rng.random() > 0.5:
        result = cv2.flip(result, 1)

    return result


def augment_dataset(dataset: Dict[str, List[np.ndarray]],
                    target_per_class: int = 100,
                    seed: int = 42) -> Dict[str, List[np.ndarray]]:
    """
    Expand dataset so every class has exactly `target_per_class` images.
    Original images are kept; the rest are augmented copies.

    IMPORTANT: call this on the TRAINING SPLIT only, never on the test split,
    so augmented copies of an image cannot appear in both train and test.

    Usage in main.py train():
        from src.augmentation import augment_dataset
        # ... load dataset dict as before ...
        dataset = augment_dataset(dataset, target_per_class=100)
        # then extract features and train as normal
    """
    rng = np.random.RandomState(seed)
    augmented = {}

    for label, images in dataset.items():
        n_orig = len(images)
        needed = max(0, target_per_class - n_orig)
        extras = []
        for i in range(needed):
            src = images[i % n_orig]          # cycle through originals
            extras.append(augment_image(src, rng))
        augmented[label] = images + extras
        print(f"  {label}: {n_orig} → {len(augmented[label])} images "
              f"(+{len(extras)} augmented)")

    return augmented