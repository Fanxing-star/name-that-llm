"""训练最终 TF-IDF SVC（公开语料 + 官方训练集），保存给 Kaggle CPU Notebook 使用。"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import vstack as sparse_vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

TRAIN = r"E:\compete\data\train.csv"
POOL = r"E:\compete\data\open_pool\ntl_open_pool.parquet"
OUT = r"E:\compete\models\svc_final.pkl"
CAP = 4000

train = pd.read_csv(TRAIN, dtype={"id": str, "prompt_id": str}, keep_default_na=False)
classes = np.sort(train["model"].unique())
pool = pd.read_parquet(POOL)
if "flag_kb_proxy_after_ruling" in pool.columns:
    pool = pool.loc[~pool["flag_kb_proxy_after_ruling"].fillna(False)]
pool = pool.rename(columns={"source_dataset": "source"})
pool = pool[["model", "text", "source"]].dropna()
pool = pool.loc[pool["model"].isin(classes)
                & pool["source"].ne("haileycheng/name-that-llm-same-prompt-passages")]
canon = lambda s: " ".join(str(s).casefold().split())
pool["canonical"] = pool["text"].map(canon)
pool = pool.loc[~pool["canonical"].isin(set(train["text"].map(canon)))]
pool = pool.drop_duplicates("canonical", keep=False)
pool = pool.sample(frac=1.0, random_state=42).groupby("model").head(CAP).reset_index(drop=True)
print("pool:", len(pool), flush=True)

vec = FeatureUnion([
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                             max_features=80_000, lowercase=False, sublinear_tf=True, dtype=np.float32)),
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=40_000,
                             lowercase=False, sublinear_tf=True, dtype=np.float32)),
])
Xp = vec.fit_transform(pool["text"].values)
Xt = vec.transform(train["text"].values)
X = sparse_vstack([Xp, Xt]).tocsr()
y = np.concatenate([pool["model"].values, train["model"].values])
w = np.concatenate([np.full(Xp.shape[0], 0.35), np.ones(len(train))])
clf = LinearSVC(C=1.5, class_weight="balanced", dual=True, max_iter=5000, random_state=42)
clf.fit(X, y, sample_weight=w)
print("classes:", clf.classes_.tolist(), flush=True)
with open(OUT, "wb") as f:
    pickle.dump({"vec": vec, "clf": clf, "classes": classes.tolist()}, f, protocol=4)
print("saved", OUT, Path(OUT).stat().st_size, flush=True)
