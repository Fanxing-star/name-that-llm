"""把 DeBERTa OOF 与 TF-IDF SVC 融合，并测试标点硬约束、Sinkhorn 软平衡。
输出：各配置在“独立 argmax / 模拟 k=2 / 完整18条”三种协议下的分数。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack as sparse_vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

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


def sinkhorn(L, alpha=0.3, rho=0.35, iters=15):
    P = np.exp(log_softmax(L))
    pred_marg = P.mean(axis=0)
    target = (1 - rho) * np.full_like(pred_marg, 1 / len(pred_marg)) + rho * pred_marg
    target = target / target.sum()
    for _ in range(iters):
        P *= (target / np.maximum(P.sum(axis=0), 1e-12))[None, :]
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    return L + alpha * np.log(np.maximum(P, 1e-12))


def full_group_ba(probs, y, g, classes):
    from scipy.optimize import linear_sum_assignment
    pred = np.empty(len(g), dtype=object)
    for p in np.unique(g):
        idx = np.where(g == p)[0]
        r, c = linear_sum_assignment(-probs[idx])
        pred[idx[r]] = classes[c]
    return balanced_accuracy_score(y, pred)


def sim_k(probs, y, g, classes, k=2, repeats=40, seed=0):
    rng = np.random.default_rng(seed)
    pred = classes[probs.argmax(axis=1)]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=r"E:\compete\data\train.csv")
    ap.add_argument("--pool", default=r"E:\compete\data\pool_v1\pool_v1.parquet")
    ap.add_argument("--svc_cap", type=int, default=6000)
    ap.add_argument("--oof", default=r"E:\compete\runs\deb_large\oof_probs.npy")
    ap.add_argument("--out", default=r"E:\compete\runs\deb_large\blend_results.json")
    args = ap.parse_args()

    train = pd.read_csv(args.train, dtype={"id": str, "prompt_id": str}, keep_default_na=False)
    texts, y, groups = train["text"].values, train["model"].values, train["prompt_id"].values
    classes = np.sort(train["model"].unique())
    fold_ids = list(GroupKFold(n_splits=5).split(texts, y, groups))
    oof = np.load(args.oof).astype(np.float32)
    print("DeBERTa OOF: 独立 %.4f" % balanced_accuracy_score(y, classes[oof.argmax(1)]), flush=True)

    pp = Path(args.pool)
    if pp.is_dir():
        pool = pd.read_parquet(pp / "ntl_open_pool.parquet")
        if "flag_kb_proxy_after_ruling" in pool.columns:
            pool = pool.loc[~pool["flag_kb_proxy_after_ruling"].fillna(False)]
        pool = pool.rename(columns={"source_dataset": "source"})
    else:
        pool = pd.read_parquet(pp)
    pool = pool[["model", "text", "source"]].dropna()
    pool = pool.loc[pool["model"].isin(classes)
                    & pool["source"].ne("haileycheng/name-that-llm-same-prompt-passages")]
    canon = lambda s: " ".join(str(s).casefold().split())
    pc = pool["text"].map(canon)
    pool = pool.loc[~pc.isin(set(train["text"].map(canon)))]
    pool = pool.sample(frac=1.0, random_state=42).groupby("model").head(args.svc_cap)
    print("pool for SVC:", len(pool), flush=True)

    vec = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 max_features=80_000, lowercase=False, sublinear_tf=True, dtype=np.float32)),
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40_000,
                                 lowercase=False, sublinear_tf=True, dtype=np.float32)),
    ])
    Xp = vec.fit_transform(pool["text"].values)
    Xt = vec.transform(texts)
    print("SVC 特征完成", flush=True)
    svc_scores = np.zeros_like(oof)
    for tr, va in fold_ids:
        clf = LinearSVC(C=1.5, class_weight="balanced", dual=True, max_iter=5000, random_state=42)
        X = sparse_vstack([Xp, Xt[tr]]).tocsr()
        yy = np.concatenate([pool["model"].values, y[tr]])
        w = np.concatenate([np.full(Xp.shape[0], 0.35), np.ones(len(tr))])
        clf.fit(X, yy, sample_weight=w)
        s = clf.decision_function(Xt[va])
        svc_scores[va] = s[:, np.argsort(clf.classes_)]
    np.save(Path(args.out).with_name("svc_scores.npy"), svc_scores)

    log_deb = log_softmax(oof)
    log_svc = log_softmax(svc_scores * 2.0)
    results = []
    for w in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for use_mask in [False, True]:
            L = (1 - w) * log_deb + w * log_svc
            if use_mask:
                Lm = apply_marks(L, texts, classes)
            else:
                Lm = L
            for alpha in [0.0, 0.15, 0.3]:
                Ls = Lm if alpha == 0 else sinkhorn(Lm, alpha=alpha)
                P = np.exp(log_softmax(Ls))
                k2m, _ = sim_k(P, y, groups, classes)
                ind = balanced_accuracy_score(y, classes[P.argmax(1)])
                results.append({"w_svc": w, "mask": use_mask, "sinkhorn": alpha,
                                "independent": round(float(ind), 4), "k2": round(k2m, 4),
                                "full_group": round(float(full_group_ba(P, y, groups, classes)), 4)})
                print(results[-1], flush=True)
    results.sort(key=lambda r: r["k2"], reverse=True)
    print("\n按 k=2 排序前 8：")
    for r in results[:8]:
        print(r)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
