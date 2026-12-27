"""Shortcut checks of Sections 3.4 and 3.6: border-pixel classifier, leaf/background blackout,
and chance level of the on-leaf ratio. Run from any folder; the project folder is the parent of this file's folder.
Needs: numpy pandas scipy scikit-learn opencv-python-headless ai-edge-litert"""
import os, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
CLASSES = ["Black_rot", "Esca", "Leaf_blight", "healthy"]

def load(split):
    X, y = [], []
    for i, c in enumerate(CLASSES):
        for f in sorted(os.listdir(ROOT / "grape_split" / split / c)):
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                X.append(cv2.cvtColor(cv2.imread(str(ROOT / "grape_split" / split / c / f)), cv2.COLOR_BGR2RGB)); y.append(i)
    return np.stack(X), np.array(y)

def pixels(X, pts): return np.concatenate([X[:, r, c, :] for r, c in pts], 1).astype(np.float32)

def leaf_mask(img):                                   # same approximate mask as the on-leaf ratio
    s = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1]
    m = cv2.threshold(s, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)

def filled(m):                                        # outer contour filled and widened, so dark lesions are covered
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(m.shape, np.uint8)
    if cs: cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 1, -1)
    return cv2.dilate(out, np.ones((9, 9), np.uint8)).astype(bool)

def cnn(X):
    it = Interpreter(model_path=str(ROOT / "outputs/tflite/mnv3_large_224_fp32.tflite")); it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]; out = []
    for x in X: it.set_tensor(i, x[None].astype(np.float32)); it.invoke(); out.append(it.get_tensor(o)[0].argmax())
    return np.array(out)

Xtr, ytr = load("train"); Xte, yte = load("test")
corners = [(0, 0), (0, 255), (255, 0), (255, 255)]; eight = corners + [(0, 127), (127, 0), (127, 255), (255, 127)]
print(f"largest class: {np.bincount(yte).max() / len(yte):.4f}")
for name, pts in (("8 border pixels", eight), ("4 corner pixels", corners)):
    acc = [(RandomForestClassifier(500, random_state=s, n_jobs=-1).fit(pixels(Xtr, pts), ytr).predict(pixels(Xte, pts)) == yte).mean() for s in range(5)]
    print(f"{name}: {np.mean(acc):.4f} (SD {np.std(acc, ddof=1):.4f})")
sh = [(RandomForestClassifier(500, random_state=0, n_jobs=-1).fit(pixels(Xtr, eight), np.random.RandomState(s).permutation(ytr)).predict(pixels(Xte, eight)) == yte).mean() for s in range(5)]
print("shuffled labels:", np.round(sh, 4))

T = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_AREA) for x in Xte])
M = np.stack([leaf_mask(x) for x in T]); F = np.stack([filled(m) for m in M])
no_leaf, no_bg = T.copy(), T.copy(); no_leaf[F] = 0; no_bg[~F] = 0
for name, X in (("full image", T), ("leaf blacked out", no_leaf), ("background blacked out", no_bg)):
    p = cnn(X); print(f"CNN, {name}: {(p == yte).mean():.4f}\n{confusion_matrix(yte, p)}")

d = pd.read_csv(ROOT / "outputs/xai_per_image.csv"); frac = M.mean((1, 2))
for m in ("Grad-CAM++", "LIME", "SHAP"):
    v = d[d.method == m].set_index("img").on_leaf; ch = frac[v.index.to_numpy()]
    print(f"{m}: on-leaf {v.mean():.3f}, chance {ch.mean():.3f}, Wilcoxon p = {stats.wilcoxon(v.to_numpy() - ch).pvalue:.1e}")
