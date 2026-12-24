"""在 v2 OOF 上做按类 logit 偏置校准（直接优化 balanced accuracy），并做折外评估。"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold

TRAIN = r"E:\compete\data\train.csv"
OOF = r"E:\compete\runs\deb_large_v2\oof_probs.npy"
SVC = r"E:\compete\runs\deb_large_v2\svc_scores.npy"

MARKS = ["\u2014", "\u2013", "\u2018", "\u2019", "\u201c", "\u201d", "\u2026"]
NEVER = {
    "claude-fable-5": {"–", "‘", "’", "“", "”", "…"},
    "claude-opus-4-6": {"–", "‘", "’", "“", "”", "…"},
    "claude-opus-4-8": {"–", "‘", "’", "“", "”", "…"},
    "claude-opus-5": {"‘", "’", "“", "”", "…"},
    "claude-sonnet-5": {"–", "‘", "’", "“", "”", "…"},
    "gemini-3.1-pro-preview": {"—", "–", "‘", "“", "”", "…"},
    "gemini-3.6-flash": {"—", "–", "‘", "“", "”", "…"},
    "gemini-3.7-flash": {"–", "‘", "“", "”", "…"},
    "gemini-3.8-flash": {"—", "–", "‘", "…"},
    "glm-5.3": {"–", "‘", "’", "“", "”", "…"},
    "glm-5.3-flash": {"‘", "’", "“", "”", "…"},
    "gpt-5.5": {"–", "‘", "…"},
    "gpt-5.6-luna": {"‘", "…"},
    "gpt-5.6-sol": {"‘", "…"},
    "gpt-5.6-terra": {"‘", "…"},
    "gpt-6-astra": {"–", "‘", "…"},
    "kimi-k3": {"‘", "…"},
    "qwen3.8-max": {"–", "‘", "…"},
}


def log_softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def apply_marks(L, texts, classes):
    out = L.copy()
    for i, t in enumerate(texts):
        present = {m for m in MARKS if m in t}
        if not present:
            continue
        banned = [j for j, c in enumerate(classes) if present & NEVER.get(c, set())]
        if 0 < len(banned) < len(classes):
            out[i, banned] = -1e6
    return out


def fit_offsets(L, y, classes, iters=4, start=0.8):
    off = np.zeros(len(classes))
    best = balanced_accuracy_score(y, classes[(L + off).argmax(1)])
    grid = np.arange(-start, start + 1e-9, 0.05)
    for it in range(iters):
        improved = False
        for j in range(len(classes)):
            cur = off[j]
            best_d = 0.0
            for d in grid:
                off[j] = cur + d
                s = balanced_accuracy_score(y, classes[(L + off).argmax(1)])
                if s > best + 1e-7:
                    best, best_d = s, d
            off[j] = cur + best_d
            if abs(best_d) > 1e-9:
                improved = True
        grid = grid * 0.5
        if not improved:
            break
    return off, best


def sim_k(pred, y, g, k=2, repeats=40, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(repeats):
        idx = []
        for p in np.unique(g):
            rows = np.where(g == p)[0]
            idx.extend(rng.choice(rows, size=min(k, len(rows)), replace=False).tolist())
        idx = np.array(idx)
        vals.append(balanced_accuracy_score(y[idx], pred[idx]))
    return float(np.mean(vals)), float(np.std(vals))


def main():
    train = pd.read_csv(TRAIN, dtype={"id": str, "prompt_id": str}, keep_default_na=False)
    y, g = train["model"].values, train["prompt_id"].values
    classes = np.sort(train["model"].unique())
    oof = np.load(OOF)
    svc = np.load(SVC)
    L = 0.8 * log_softmax(oof) + 0.2 * log_softmax(2.0 * svc)
    L = apply_marks(L, train["text"].values, classes)

    base = classes[L.argmax(1)]
    print(f"未校准: 独立 {balanced_accuracy_score(y, base):.4f}, k2 {sim_k(base, y, g)[0]:.4f}")

    folds = list(GroupKFold(n_splits=5).split(L, y, g))
    pred = np.empty(len(y), dtype=object)
    all_off = []
    for tr, va in folds:
        off, s = fit_offsets(L[tr], y[tr], classes)
        all_off.append(off)
        pred[va] = classes[(L[va] + off).argmax(1)]
        print(f"  fold cal acc {s:.4f} offsets {np.round(off,2)}", flush=True)
    ind = balanced_accuracy_score(y, pred)
    k2m, k2s = sim_k(pred, y, g)
    print(f"折外校准: 独立 {ind:.4f}, k2 {k2m:.4f} ± {k2s:.4f}")

    # 全量拟合，仅看上限
    off_all, s_all = fit_offsets(L, y, classes)
    pred_all = classes[(L + off_all).argmax(1)]
    print(f"全量校准(偏乐观): 独立 {balanced_accuracy_score(y, pred_all):.4f}, "
          f"k2 {sim_k(pred_all, y, g)[0]:.4f}")
    print("全量 offsets:", np.round(off_all, 3).tolist())

    rec = {c: float(np.mean(pred[y == c] == c)) for c in classes}
    print("折外校准每类召回：")
    for c, r in sorted(rec.items(), key=lambda kv: kv[1]):
        print(f"  {c:26s} {r:.3f}")

    json.dump({"cv_independent": ind, "cv_k2": k2m, "cv_k2_std": k2s,
               "offsets": off_all.tolist(), "classes": classes.tolist()},
              open(r"E:\compete\runs\deb_large_v2\calibration.json", "w"),
              indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
