"""离线 GPU 训练 DeBERTa：先在公开语料预训练，再按 prompt 分组五折微调官方训练集。
评估同时给出：独立 argmax、模拟隐藏测试 k=2、完整 18 条匈牙利（仅作对照）。
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def canon(s):
    return " ".join(str(s).casefold().split())


def norm_label(x):
    s = str(x).strip().lower()
    for pre in ("openai/", "google/", "anthropic/", "zhipu/", "z-ai/", "moonshotai/", "qwen/"):
        if s.startswith(pre):
            s = s[len(pre):]
    s = s.split("@")[0]
    return s


def load_pool(path):
    p = Path(path)
    if p.is_dir():
        main = p / "ntl_open_pool.parquet"
        if main.exists():
            pool = pd.read_parquet(main)
            if "flag_kb_proxy_after_ruling" in pool.columns:
                pool = pool.loc[~pool["flag_kb_proxy_after_ruling"].fillna(False)].copy()
        else:
            frames = []
            for f in sorted(p.glob("*.csv")):
                if f.stat().st_size > 1_000_000:
                    frames.append(pd.read_csv(f, low_memory=False))
            for f in sorted(p.glob("*.parquet")):
                if f.name not in ("prompts.parquet", "gemini37_unverified.parquet"):
                    frames.append(pd.read_parquet(f))
            pool = pd.concat(frames, ignore_index=True)
        print("pool columns:", list(pool.columns), flush=True)
    else:
        pool = pd.read_parquet(p)
    if "prompt_group" in pool.columns:
        pool = pool.rename(columns={"prompt_group": "prompt_id"})
    if "source_dataset" in pool.columns:
        pool = pool.rename(columns={"source_dataset": "source"})
    text_col = next(c for c in ["text", "passage", "content", "completion"] if c in pool.columns)
    label_col = next(c for c in ["model", "label", "model_served", "model_name"] if c in pool.columns)
    keep = {text_col: "text", label_col: "model"}
    if "prompt_id" in pool.columns:
        keep["prompt_id"] = "prompt_id"
    if "source" in pool.columns:
        keep["source"] = "source"
    pool = pool[list(keep)].rename(columns=keep)
    if "prompt_id" not in pool:
        pool["prompt_id"] = np.arange(len(pool)).astype(str)
    if "source" not in pool:
        pool["source"] = "pool"
    return pool.dropna(subset=["text", "model"])


class TextDS(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len,
                             padding=False, return_attention_mask=True)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i], dtype=torch.long) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item


def collate(batch):
    keys = [k for k in batch[0] if k != "labels"]
    out = {k: torch.nn.utils.rnn.pad_sequence([b[k] for b in batch], batch_first=True,
                                              padding_value=0) for k in keys}
    out["labels"] = torch.stack([b["labels"] for b in batch])
    return out


@torch.inference_mode()
def predict_probs(model, texts, tokenizer, max_len, batch_size=32):
    model.eval()
    ds = TextDS(texts, [0] * len(texts), tokenizer, max_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0)
    outs = []
    for batch in dl:
        batch = {k: v.to(model.device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(**batch).logits.float()
        outs.append(logits.cpu().numpy())
    return np.concatenate(outs)


def train_model(model, texts, labels, tokenizer, max_len, epochs, lr, batch_size,
                grad_accum, class_weights=None, seed=42, log_every=50):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    ds = TextDS(texts, labels, tokenizer, max_len)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = max(1, len(dl) // grad_accum) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    weight = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32,
                                                             device=model.device)
    lossf = nn.CrossEntropyLoss(weight=weight)
    model.train()
    for ep in range(epochs):
        t0 = time.time()
        running = 0.0
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(dl):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"]).logits
                loss = lossf(logits, batch["labels"]) / grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * grad_accum
            if (i + 1) % grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched.last_epoch < steps - 1:
                    sched.step()
            if (i + 1) % log_every == 0:
                print(f"    step {i+1}/{len(dl)} loss {running/(i+1):.4f}", flush=True)
        print(f"  epoch {ep+1}/{epochs} loss {running/max(1,len(dl)):.4f} "
              f"time {time.time()-t0:.0f}s", flush=True)
    return model


def full_group_ba(probs, y, g, classes):
    pred = np.empty(len(g), dtype=object)
    for p in np.unique(g):
        idx = np.where(g == p)[0]
        r, c = linear_sum_assignment(-probs[idx])
        pred[idx[r]] = classes[c]
    return balanced_accuracy_score(y, pred), pred


def simulate_k(probs, y, g, classes, k=2, repeats=40, seed=0):
    rng = np.random.default_rng(seed)
    scores = []
    pred_all = classes[probs.argmax(axis=1)]
    for _ in range(repeats):
        idx = []
        for p in np.unique(g):
            rows = np.where(g == p)[0]
            take = rng.choice(rows, size=min(k, len(rows)), replace=False)
            idx.extend(take.tolist())
        idx = np.array(idx)
        scores.append(balanced_accuracy_score(y[idx], pred_all[idx]))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=r"E:\compete\data\train.csv")
    ap.add_argument("--pool", default=r"E:\compete\data\pool_v1\pool_v1.parquet")
    ap.add_argument("--model_dir", default=r"E:\compete\models\deberta-v3-large")
    ap.add_argument("--out_dir", default=r"E:\compete\runs\deb_large")
    ap.add_argument("--max_len", type=int, default=320)
    ap.add_argument("--epochs_pool", type=int, default=1)
    ap.add_argument("--epochs_fold", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr_pool", type=float, default=1.5e-5)
    ap.add_argument("--lr_fold", type=float, default=5e-6)
    ap.add_argument("--cap_per_class", type=int, default=12000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(args.train, dtype={"id": str, "prompt_id": str}, keep_default_na=False)
    classes = np.sort(train["model"].unique())
    cidx = {c: i for i, c in enumerate(classes)}

    if args.smoke:
        train = train.groupby("prompt_id").head(2).reset_index(drop=True)
        print("SMOKE train", len(train), flush=True)

    pool = load_pool(args.pool)
    pool["model"] = pool["model"].map(norm_label)
    pool = pool.loc[pool["model"].isin(classes)].copy()
    pool["canonical"] = pool["text"].map(canon)
    official = set(train["text"].map(canon))
    pool = pool.loc[pool["canonical"].ne("") & ~pool["canonical"].isin(official)]
    pool = pool.drop_duplicates("canonical", keep=False)
    if args.cap_per_class:
        pool = pool.sample(frac=1.0, random_state=42).groupby("model").head(args.cap_per_class)
    pool = pool.reset_index(drop=True)
    print("pool after filter:", len(pool), pool["model"].value_counts().to_dict(), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False)
    print("tokenizer:", type(tokenizer).__name__, flush=True)

    def new_model():
        m = AutoModelForSequenceClassification.from_pretrained(
            args.model_dir, num_labels=len(classes), ignore_mismatched_sizes=True,
            torch_dtype=torch.float32)
        if torch.cuda.is_available():
            m.cuda()
            m.gradient_checkpointing_enable()
        return m

    # 阶段 A：公开语料预训练
    backbone_dir = Path(args.out_dir) / "pool_backbone"
    if args.epochs_pool > 0 and not (backbone_dir / "config.json").exists():
        print("阶段A：公开语料预训练", flush=True)
        model = new_model()
        counts = pool["model"].value_counts()
        cw = np.array([len(pool) / (len(classes) * counts.get(c, 1)) for c in classes], dtype=np.float32)
        train_model(model, pool["text"].values, pool["model"].map(cidx).values, tokenizer,
                    args.max_len, args.epochs_pool, args.lr_pool, args.batch, args.grad_accum,
                    class_weights=cw, seed=args.seed)
        backbone_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(backbone_dir)
        tokenizer.save_pretrained(backbone_dir)
        print("阶段A完成 ->", backbone_dir, flush=True)
    else:
        print("跳过阶段A，使用", backbone_dir, flush=True)

    # 阶段 B：五折
    base_dir = backbone_dir if (backbone_dir / "config.json").exists() else Path(args.model_dir)
    print("阶段B 基座:", base_dir, flush=True)
    texts, y, groups = train["text"].values, train["model"].values, train["prompt_id"].values
    folds = list(GroupKFold(n_splits=args.folds).split(texts, y, groups))
    oof_probs = np.zeros((len(train), len(classes)), dtype=np.float32)
    for fi, (tr, va) in enumerate(folds):
        print(f"阶段B fold {fi+1}/{args.folds}: train {len(tr)} val {len(va)}", flush=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            base_dir, num_labels=len(classes), ignore_mismatched_sizes=True,
            torch_dtype=torch.float32)
        if torch.cuda.is_available():
            model.cuda()
            model.gradient_checkpointing_enable()
        train_model(model, texts[tr], np.array([cidx[v] for v in y[tr]]), tokenizer,
                    args.max_len, args.epochs_fold, args.lr_fold, args.batch, args.grad_accum,
                    seed=args.seed)
        probs = predict_probs(model, texts[va], tokenizer, args.max_len)
        oof_probs[va] = torch.softmax(torch.tensor(probs), dim=1).numpy()
        fold_dir = Path(args.out_dir) / f"fold{fi}"
        model.save_pretrained(fold_dir)
        tokenizer.save_pretrained(fold_dir)
        np.save(Path(args.out_dir) / f"oof_fold{fi}.npy", oof_probs[va])

    np.save(Path(args.out_dir) / "oof_probs.npy", oof_probs)
    ind = balanced_accuracy_score(y, classes[oof_probs.argmax(axis=1)])
    k2_mean, k2_std = simulate_k(oof_probs, y, groups, classes, k=2, repeats=40)
    full_ba, full_pred = full_group_ba(oof_probs, y, groups, classes)
    print(f"\n独立 argmax 平衡准确率: {ind:.4f}")
    print(f"模拟隐藏测试 k=2: {k2_mean:.4f} ± {k2_std:.4f}")
    print(f"完整18条匈牙利(虚高参考): {full_ba:.4f}")
    json.dump({"independent": ind, "k2_mean": k2_mean, "k2_std": k2_std,
               "full_group": full_ba, "pool_rows": int(len(pool))},
              open(Path(args.out_dir) / "metrics.json", "w"), indent=2, ensure_ascii=False)

    # 最终模型：全部 train（用于提交）
    print("训练最终模型（全部 train）...", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_dir, num_labels=len(classes), ignore_mismatched_sizes=True,
        torch_dtype=torch.float32)
    if torch.cuda.is_available():
        model.cuda()
        model.gradient_checkpointing_enable()
    train_model(model, texts, np.array([cidx[v] for v in y]), tokenizer, args.max_len,
                args.epochs_fold, args.lr_fold, args.batch, args.grad_accum, seed=args.seed)
    final_dir = Path(args.out_dir) / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    json.dump(list(classes), open(Path(args.out_dir) / "classes.json", "w"), indent=2)
    print("完成 ->", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
