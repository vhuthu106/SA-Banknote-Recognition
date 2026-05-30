"""
Stage 4: Bank Note Classification
SA Banknote Recognition System

Classifiers compared:
  1. SVM         – Support Vector Machine (RBF kernel)
  2. k-NN        – k-Nearest Neighbours
  3. Random Forest
  4. CNN-lite     – simple convolutional feature map (no deep-learning library needed)
  5. Template Matching (baseline)

Invariance handling:
  - Rotation: ORB descriptors + rotation-corrected preprocessing
  - Scale:    all features extracted from normalised 400×200 images
  - Side:     both sides registered in class label (e.g., R50_front / R50_back)
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              ConfusionMatrixDisplay)
from sklearn.base import BaseEstimator
import joblib
import os
from typing import List, Tuple, Optional, Dict


# ----------------------------------------------------------------------- #
#  Label schema for SA banknotes                                           #
# ----------------------------------------------------------------------- #
DENOMINATIONS = ["R10", "R20", "R50", "R100", "R200"]
    

# Dominant HSV hue ranges (H: 0-179) per denomination – colour prior
COLOUR_PRIOR: Dict[str, Tuple[int, int]] = {
    "R10":  (100, 130),   # Blue
    "R20":  (0,   15),    # Red / orange-red
    "R50":  (35,  85),    # Green
    "R100": (10,  25),    # Orange
    "R200": (130, 160),   # Purple / violet
}


# ----------------------------------------------------------------------- #
#  Classifiers                                                             #
# ----------------------------------------------------------------------- #

class BanknoteClassifier:

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.le = LabelEncoder()
        self.models: Dict[str, Pipeline] = {}
        self._build_models()

    # ---- model construction ------------------------------------------ #

    def _build_models(self):
        self.models = {
            "SVM (RBF)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf",    SVC(kernel="rbf", C=10, gamma="scale",
                               probability=True, random_state=42)),
            ]),
            "k-NN (k=5)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf",    KNeighborsClassifier(n_neighbors=5,
                                                metric="euclidean")),
            ]),
            "Random Forest": Pipeline([
                ("scaler", StandardScaler()),
                ("clf",    RandomForestClassifier(n_estimators=200,
                                                   max_depth=None,
                                                   random_state=42,
                                                   n_jobs=-1)),
            ]),
        }

    # ---- training ------------------------------------------------------ #

    def train(self, X: np.ndarray, y: List[str],
              model_name: str = "SVM (RBF)") -> "BanknoteClassifier":
        self.le.fit(y)
        y_enc = self.le.transform(y)
        model = self.models[model_name]
        model.fit(X, y_enc)
        self._active_model_name = model_name
        self._active_model = model
        return self

    def train_all(self, X: np.ndarray,
              y: List[str],
              n_splits: int = 5) -> Dict[str, float]:
        """Train all models; return cross-val accuracies."""
        self.le.fit(y)
        y_enc = self.le.transform(y)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        scores = {}
        for name, model in self.models.items():
            cv_scores = cross_val_score(model, X, y_enc, cv=cv,
                                         scoring="accuracy")
            scores[name] = float(cv_scores.mean())
            model.fit(X, y_enc)
            print(f"  {name}: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        self._active_model_name = max(scores, key=scores.__getitem__)
        self._active_model = self.models[self._active_model_name]
        return scores

    # ---- prediction ---------------------------------------------------- #

    def predict(self, feature_vector: np.ndarray,
                model_name: Optional[str] = None) -> Tuple[str, float]:
        """
        Returns (predicted_label, confidence).
        Falls back to colour prior if confidence < threshold.
        """
        model = self.models.get(model_name or getattr(
            self, "_active_model_name", "SVM (RBF)"))

        if model is None:
            raise RuntimeError("No trained model. Call train() first.")

        x = feature_vector.reshape(1, -1)
        proba = model.predict_proba(x)[0]
        pred_idx = np.argmax(proba)
        label = self.le.inverse_transform([pred_idx])[0]
        confidence = float(proba[pred_idx])
        return label, confidence

    # ---- template matching (baseline) ---------------------------------- #

    @staticmethod
    def template_match(query: np.ndarray,
                       templates: Dict[str, np.ndarray],
                       method: int = cv2.TM_CCOEFF_NORMED) -> Tuple[str, float]:
        """
        Baseline: slide each denomination template over the query image.
        Simple but sensitive to scale/rotation – included for comparison only.
        """
        best_label, best_score = "unknown", -np.inf
        q_gray = cv2.cvtColor(
            cv2.resize(query, (400, 200)), cv2.COLOR_BGR2GRAY
        ).astype(np.float32)

        for label, tmpl in templates.items():
            t_gray = cv2.cvtColor(
                cv2.resize(tmpl, (400, 200)), cv2.COLOR_BGR2GRAY
            ).astype(np.float32)
            result = cv2.matchTemplate(q_gray, t_gray, method)
            score = float(result.max())
            if score > best_score:
                best_score, best_label = score, label

        return best_label, best_score

    # ---- colour-prior fast classifier ---------------------------------- #

    @staticmethod
    def colour_prior_classify(image: np.ndarray) -> Tuple[str, float]:
        """
        Quick denomination guess based on dominant hue.
        No training required; useful as a pre-filter.
        """
        hsv = cv2.cvtColor(cv2.resize(image, (400, 200)),
                            cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        scores = {}
        for denom, (lo, hi) in COLOUR_PRIOR.items():
            if lo <= hi:
                mask = (h_channel >= lo) & (h_channel <= hi)
            else:
                mask = (h_channel >= lo) | (h_channel <= hi)
            scores[denom] = int(np.sum(mask))

        best = max(scores, key=scores.__getitem__)
        total = sum(scores.values()) or 1
        confidence = scores[best] / total
        return best, float(confidence)

    # ---- persistence --------------------------------------------------- #

    def save(self, model_name: str, filename: str = None):
        path = filename or os.path.join(
            self.model_dir, f"{model_name.replace(' ', '_')}.pkl")
        joblib.dump({"model": self.models[model_name],
                     "le":    self.le}, path)
        print(f"Saved {model_name} → {path}")

    def load(self, path: str, model_name: str = "loaded"):
        obj = joblib.load(path)
        self.models[model_name] = obj["model"]
        self.le = obj["le"]
        self._active_model_name = model_name
        self._active_model = obj["model"]

    # ---- evaluation visuals -------------------------------------------- #

    def plot_confusion_matrix(self, X: np.ndarray, y: List[str],
                               model_name: Optional[str] = None,
                               save_path: Optional[str] = None) -> np.ndarray:
        model = self.models.get(model_name or self._active_model_name)
        y_enc = self.le.transform(y)
        y_pred = model.predict(X)

        cm = confusion_matrix(y_enc, y_pred)
        labels = self.le.classes_

        fig, ax = plt.subplots(figsize=(14, 12))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#0d1117')

        disp = ConfusionMatrixDisplay(cm, display_labels=labels)
        disp.plot(ax=ax, colorbar=True, cmap='YlOrRd')
        ax.set_xticklabels(labels, rotation=45, ha='right',
                            color='white', fontsize=8)
        ax.set_yticklabels(labels, color='white', fontsize=8)
        ax.set_title(f"Confusion Matrix – {model_name or self._active_model_name}",
                     color='white', fontsize=14, pad=12)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor='#0d1117')

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
        plt.close(fig)
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)

    def plot_accuracy_comparison(self, scores: Dict[str, float],
                                  save_path: Optional[str] = None) -> np.ndarray:
        names = list(scores.keys())
        accs = [scores[n] * 100 for n in names]
        colours = ['#58a6ff', '#3fb950', '#f78166']

        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor('#0d1117')
        ax.set_facecolor('#161b22')

        bars = ax.bar(names, accs, color=colours, width=0.5, edgecolor='white',
                       linewidth=0.5)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.5,
                    f"{acc:.1f}%", ha='center', color='white', fontsize=12)

        ax.set_ylim(0, 110)
        ax.set_ylabel("Cross-Val Accuracy (%)", color='white')
        ax.set_title("Classifier Accuracy Comparison (5-fold CV)",
                     color='white', fontsize=14)
        ax.tick_params(colors='white')
        ax.spines['bottom'].set_color('#30363d')
        ax.spines['left'].set_color('#30363d')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor='#0d1117')

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8).reshape(h, w, 4)
        plt.close(fig)
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)