"""
SA Banknote Recognition System – Main Pipeline
============================================================
Orchestrates all four stages:
  1. Preprocessing & Enhancement
  2. Segmentation
  3. Feature Extraction
  4. Classification

Usage:
  python main.py --image path/to/note.jpg
  python main.py --demo          # synthetic demo with generated test images
  python main.py --train dir/    # train on a labelled directory
"""

import argparse
import os
import sys
import time
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.preprocessing import BanknotePreprocessor
from src.segmentation import BanknoteSegmenter
from src.feature_extraction import BanknoteFeatureExtractor
from src.classification import BanknoteClassifier, COLOUR_PRIOR
from src.augmentation import augment_dataset



# ----------------------------------------------------------------------- #
#  Synthetic image generator (for demo without real dataset)              #
# ----------------------------------------------------------------------- #

NOTE_COLOURS = {
    "R10":  (180, 120, 50),
    "R20":  (50,  50, 200),
    "R50":  (50,  160, 50),
    "R100": (50,  130, 220),
    "R200": (160, 60, 130),
}


def generate_synthetic_note(denomination: str, side: str,
                              era: str, size=(800, 400)) -> np.ndarray:
    w, h = size
    base_colour = NOTE_COLOURS.get(denomination.split("_")[0], (128, 128, 128))
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for x in range(w):
        ratio = x / w
        col = tuple(int(c * (0.6 + 0.4 * ratio)) for c in base_colour)
        img[:, x] = col
    rng = np.random.RandomState(hash(denomination + side + era) % (2**31))
    for _ in range(8):
        freq = rng.uniform(5, 30)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.randint(8, 20)
        for y in range(h):
            offset = int(amp * np.sin(freq * y / h + phase))
            x0 = max(0, min(w - 1, w // 4 + offset))
            col = tuple(min(255, c + 40) for c in base_colour)
            cv2.line(img, (x0, y), (x0, y), col, 1)
    cv2.rectangle(img, (10, 10), (w - 10, h - 10),
                  tuple(min(255, c + 60) for c in base_colour), 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    denom_label = denomination.split("_")[0]
    cv2.putText(img, denom_label, (40, h - 40), font, 3,
                (255, 255, 255), 5, cv2.LINE_AA)
    cv2.putText(img, f"{era.upper()} | {side.upper()}", (40, 60),
                font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "SOUTH AFRICAN RESERVE BANK", (w // 2 - 220, 40),
                font, 0.7, (255, 255, 200), 2, cv2.LINE_AA)
    for _ in range(200):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        r = rng.randint(2, 6)
        dot_col = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        cv2.circle(img, (cx, cy), r, dot_col, -1)
    noise = rng.normal(0, 10, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def generate_dataset(n_per_class: int = 10) -> dict:
    dataset = {}
    for denom in NOTE_COLOURS:
        imgs = []
        for i in range(n_per_class):
            img = generate_synthetic_note(denom, "front", "new")
            angle = np.random.uniform(-30, 30)
            M = cv2.getRotationMatrix2D((400, 200), angle, 1.0)
            img = cv2.warpAffine(img, M, (800, 400))
            imgs.append(img)
        dataset[denom] = imgs
    return dataset





# ----------------------------------------------------------------------- #
#  Pipeline                                                                #
# ----------------------------------------------------------------------- #

class SABanknoteSystem:

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.preprocessor = BanknotePreprocessor(output_dir)
        self.segmenter     = BanknoteSegmenter()
        self.extractor     = BanknoteFeatureExtractor()
        self.classifier    = BanknoteClassifier(
            model_dir=os.path.join(output_dir, "models"))

        self.is_trained = False

    # ------------------------------------------------------------------ #
    # FIX: load model from disk if it exists                              #
    # ------------------------------------------------------------------ #

    def load_model_if_available(self, model_path: str = None):
        """
        Try to load the best saved model.  Sets self.is_trained = True on
        success so that process_image() uses the classifier instead of the
        colour-prior fallback.
        """
        if model_path is None:
            model_path = os.path.join(self.output_dir, "models", "best_model.pkl")

        if os.path.exists(model_path):
            try:
                self.classifier.load(model_path)
                self.is_trained = True
                print(f"  [Model loaded] {model_path}")
                # Report what classes the model knows about
                if hasattr(self.classifier, 'le') and hasattr(self.classifier.le, 'classes_'):
                    print(f"  [Classes] {list(self.classifier.le.classes_)}")
            except Exception as e:
                print(f"  [WARNING] Could not load model: {e}")
                self.is_trained = False
        else:
            print(f"  [WARNING] No saved model at {model_path} — using colour-prior fallback")

    # ------------------------------------------------------------------ #
    # FIX: strip era/side suffix so label maps to bare denomination       #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _coerce_label(raw_label: str) -> str:
        """
        The classifier may be trained on fine-grained labels like
        'R20_new_front' OR on bare labels like 'R20'.  Either way we want
        to return only the denomination portion (R10/R20/R50/R100/R200)
        so the caller sees a consistent result.
        """
        # raw_label is already something like 'R20' or 'R20_new_front'
        return raw_label.split("_")[0]

    # ---- single-image processing ---------------------------------------- #


    def process_image(self, image: np.ndarray,
                      verbose: bool = True) -> dict:
        t0 = time.time()
        results = {}

        # Stage 1: Preprocessing
        preprocessed = self.preprocessor.preprocess(image, method="clahe")
        results["preprocessed"] = preprocessed

        # Stage 2: Segmentation
        mask, segmented = self.segmenter.segment(preprocessed, method="canny")
        results["mask"]      = mask
        results["segmented"] = segmented

        # Stage 3: Feature Extraction
        features = self.extractor.extract_combined(preprocessed)
        results["features"] = features

        # Stage 4: Classification
        # FIX: always attempt trained model first; colour-prior is a fallback
        if self.is_trained:
            label, confidence = self.classifier.predict(features)
            
        else:
            # Colour-prior already returns bare denomination ('R20' etc.)
            label, confidence = self.classifier.colour_prior_classify(preprocessed)

        results["label"]      = label
        results["confidence"] = confidence
        results["elapsed_ms"] = (time.time() - t0) * 1000

        if verbose:
            print(f"  Prediction : {label}")
            print(f"  Confidence : {confidence:.1%}")
            print(f"  Time       : {results['elapsed_ms']:.1f} ms")

        return results

    # ---- training -------------------------------------------------------- #

    def train(self, dataset: dict) -> dict:
        """
        Train on dataset dict {label: [images]}.

        FIX: validates there are enough samples per class for k-NN and
        cross-validation, and uses a safe CV split count.
        """
        print("\n[Stage 3+4] Extracting features and training classifiers …")
        X, y = [], []
        for label, images in dataset.items():
            for img in images:
                prep = self.preprocessor.preprocess(img, method="clahe")
                feat = self.extractor.extract_combined(prep)
                X.append(feat)
                y.append(label)

        X = np.array(X)
        n_samples   = len(X)
        n_classes   = len(set(y))
        min_per_cls = min(y.count(lbl) for lbl in set(y))

        print(f"  Feature matrix   : {X.shape}")
        print(f"  Classes          : {n_classes}  ({sorted(set(y))})")
        print(f"  Samples/class    : min={min_per_cls}")

        # ------------------------------------------------------------------ #
        # FIX: warn if dataset is too small and choose safe n_splits         #
        # ------------------------------------------------------------------ #
        MIN_RECOMMENDED = 20  # per class
        if min_per_cls < MIN_RECOMMENDED:
            print(f"\n  ⚠  WARNING: Only {min_per_cls} image(s) per class (recommended ≥{MIN_RECOMMENDED}).")
            print(f"     Cross-val scores will be unreliable.  Add more images for a")
            print(f"     trustworthy model.\n")

        # Safe n_splits: must be ≤ min samples per class, and ≥ 2
        safe_splits = max(2, min(5, min_per_cls))
        print(f"  Using {safe_splits}-fold CV (capped to min samples/class={min_per_cls})")

        scores = self.classifier.train_all(X, y, n_splits=safe_splits)
        self.is_trained = True

        # Save best model
        best = max(scores, key=scores.__getitem__)
        save_path = os.path.join(self.output_dir, "models", "best_model.pkl")
        self.classifier.save(best, save_path)

        return scores

    # ---- demo run -------------------------------------------------------- #

    def run_demo(self):
        print("=" * 60)
        print(" SA BANKNOTE RECOGNITION SYSTEM – DEMO")
        print("=" * 60)

        print("\n[Step 0] Generating synthetic SA banknote dataset …")
        dataset = generate_dataset(n_per_class=8)
        total = sum(len(v) for v in dataset.values())
        print(f"  {len(dataset)} classes × 8 images = {total} images")

        print("\n[Stage 1] Preprocessing & Enhancement …")
        sample = dataset["R50"][0]
        self.preprocessor.compare_methods(
            sample, save_path=os.path.join(self.output_dir, "preprocessing_comparison.png"))
        print("  Saved preprocessing_comparison.png")

        print("\n[Stage 2] Segmentation …")
        prep_sample = self.preprocessor.preprocess(sample, method="clahe")
        self.segmenter.compare_methods(
            prep_sample,
            save_path=os.path.join(self.output_dir, "segmentation_comparison.png"))
        print("  Saved segmentation_comparison.png")

        print("\n[Stage 3] Feature Extraction …")
        self.extractor.compare_features(
            prep_sample,
            save_path=os.path.join(self.output_dir, "feature_comparison.png"))
        print("  Saved feature_comparison.png")

        print("\n[Stage 4] Classification …")
        scores = self.train(dataset)

        self.classifier.plot_accuracy_comparison(
            scores,
            save_path=os.path.join(self.output_dir, "accuracy_comparison.png"))
        print("  Saved accuracy_comparison.png")

        print("\n[Inference Test] Running on 5 unseen synthetic notes …")
        test_notes = [
            ("R10",  generate_synthetic_note("R10", "front", "new")),
            ("R20",   generate_synthetic_note("R20", "back",  "old")),
            ("R50",  generate_synthetic_note("R50", "front", "new")),
            ("R100",  generate_synthetic_note("R100", "back", "old")),
            ("R200", generate_synthetic_note("R200", "front", "new")),
        ]

        results_summary = []
        for true_label, img in test_notes:
            print(f"\n  Ground truth: {true_label}")
            res = self.process_image(img)
            results_summary.append({
                "true":  true_label,
                "pred":  res["label"],
                "conf":  res["confidence"],
                "ms":    res["elapsed_ms"],
            })

        with open(os.path.join(self.output_dir, "results_summary.json"), "w") as f:
            json.dump(results_summary, f, indent=2)

        print("\n" + "=" * 60)
        print(" DEMO COMPLETE – outputs saved to:", self.output_dir)
        print("=" * 60)
        return results_summary


# ----------------------------------------------------------------------- #
#  CLI entry point                                                         #
# ----------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="SA Banknote Recognition System")
    parser.add_argument("--image",  type=str, help="Path to a single banknote image")
    parser.add_argument("--demo",   action="store_true", help="Run full demo with synthetic data")
    parser.add_argument("--train",  type=str, help="Train on labelled directory (subdir=label)")
    parser.add_argument("--output", type=str, default="outputs",
                        help="Output directory (default: outputs/)")
    parser.add_argument("--model",  type=str, default=None,
                        help="Path to a specific .pkl model file (optional)")
    args = parser.parse_args()

    system = SABanknoteSystem(output_dir=args.output)

    # ------------------------------------------------------------------ #
    if args.demo:
        system.run_demo()

    # ------------------------------------------------------------------ #
    elif args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"ERROR: Cannot read image: {args.image}")
            sys.exit(1)

        # FIX: load model before predicting
        model_path = args.model or os.path.join(args.output, "models", "best_model.pkl")
        system.load_model_if_available(model_path)

        print(f"Processing: {args.image}")
        system.process_image(img)

    # ------------------------------------------------------------------ #
    elif args.train:
        # FIX: extension whitelist + .DS_Store / hidden-file guard +
        #      diagnostic print per class
        VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
        dataset = {}

        for label in sorted(os.listdir(args.train)):
            if label.startswith("."):       # skip .DS_Store etc.
                continue
            label_dir = os.path.join(args.train, label)
            if not os.path.isdir(label_dir):
                continue

            imgs = []
            for fname in sorted(os.listdir(label_dir)):
                if fname.startswith("."):
                    continue
                ext = os.path.splitext(fname)[1].lower()
                if ext not in VALID_EXTS:
                    continue
                path = os.path.join(label_dir, fname)
                img = cv2.imread(path)
                if img is not None:
                    imgs.append(img)
                else:
                    print(f"  WARNING: Could not read {path}")

            if imgs:
                dataset[label] = imgs
                print(f"  Loaded {len(imgs):3d} image(s)  →  class '{label}'")
            else:
                print(f"  SKIP: no valid images in '{label_dir}'")

        if not dataset:
            print("ERROR: No images found in", args.train)
            print("  Expected structure:  <train_dir>/<class_label>/<image.jpg>")
            sys.exit(1)

        # ----------------------------------------------------------
        # Hold out one image per class for inference testing BEFORE
        # augmentation, so test images are never seen during training
        # ----------------------------------------------------------
        holdout = {}
        train_dataset = {}
        for label, images in dataset.items():
            if len(images) >= 2:
                holdout[label]       = [images[-1]]   # last image held out
                train_dataset[label] = images[:-1]
            else:
                # Only 1 image — use it for both (warn the user)
                holdout[label]       = [images[0]]
                train_dataset[label] = images
                print(f"  WARNING: only 1 image for '{label}' — holdout overlaps training")

        # ----------------------------------------------------------
        # Augment training split only (holdout stays untouched)
        # ----------------------------------------------------------
        print("\n[Augmentation] Expanding training set …")
        train_dataset = augment_dataset(train_dataset, target_per_class=100)

        # ----------------------------------------------------------
        # Pick a sample image for visualisations
        # ----------------------------------------------------------
        sample_label = list(train_dataset.keys())[0]
        sample = train_dataset[sample_label][0]

        # ----------------------------------------------------------
        # Generate visual outputs like demo mode
        # ----------------------------------------------------------
        print("\n[Stage 1] Preprocessing & Enhancement …")
        system.preprocessor.compare_methods(
            sample,
            save_path=os.path.join(args.output, "preprocessing_comparison.png")
        )
        print("  Saved preprocessing_comparison.png")

        print("\n[Stage 2] Segmentation …")
        prep_sample = system.preprocessor.preprocess(sample, method="clahe")
        system.segmenter.compare_methods(
            prep_sample,
            save_path=os.path.join(args.output, "segmentation_comparison.png")
        )
        print("  Saved segmentation_comparison.png")

        print("\n[Stage 3] Feature Extraction …")
        system.extractor.compare_features(
            prep_sample,
            save_path=os.path.join(args.output, "feature_comparison.png")
        )
        print("  Saved feature_comparison.png")

        # ----------------------------------------------------------
        # Train model on augmented training split
        # ----------------------------------------------------------
        scores = system.train(train_dataset)

        # ----------------------------------------------------------
        # Accuracy comparison graph
        # ----------------------------------------------------------
        system.classifier.plot_accuracy_comparison(
            scores,
            save_path=os.path.join(args.output, "accuracy_comparison.png")
        )
        print("  Saved accuracy_comparison.png")

        # ----------------------------------------------------------
        # Run inference tests on held-out images (unseen during training)
        # ----------------------------------------------------------
        print("\n[Inference Test] Running predictions on held-out images …")

        results_summary = []

        for label, images in holdout.items():
            img = images[0]
            print(f"\n  Ground truth: {label}")
            res = system.process_image(img)
            results_summary.append({
                "true": label,
                "pred": res["label"],
                "conf": float(res["confidence"]),
                "ms":   float(res["elapsed_ms"]),
            })

        # Save summary
        with open(os.path.join(args.output, "results_summary.json"), "w") as f:
            json.dump(results_summary, f, indent=2)

        print("\nSaved results_summary.json")






    # ------------------------------------------------------------------ #
    else:
        parser.print_help()


if __name__ == "__main__":
    main()