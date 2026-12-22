# -*- coding: utf-8 -*-
"""金标准评测：60 条人工标注（含 4 条歧义样本单列），对比模型与关键词基线。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import mock_llm, store
from .taxonomy import SENTIMENTS, THEME_CODES, THEME_NAMES

GOLD_PATH = store.DATA_DIR / "gold.json"


def load_gold(path: str | Path = GOLD_PATH) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    f1s = []
    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        if tp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1s.append(2 * prec * rec / (prec + rec))
    return round(sum(f1s) / len(f1s), 3) if f1s else 0.0


def score(gold: list[dict], preds: dict[tuple[str, int], tuple[str, str]]) -> dict:
    """gold: 金标准列表；preds: {(platform, comment_id): (theme, sentiment)}。"""
    rows = []
    for g in gold:
        key = (g["platform"], int(g["comment_id"]))
        p = preds.get(key)
        if p is None:
            continue
        rows.append({
            "idx": g["idx"], "platform": g["platform"], "comment_id": int(g["comment_id"]),
            "content": g["content"], "gold_theme": g["gold_theme"], "gold_sentiment": g["gold_sentiment"],
            "pred_theme": p[0], "pred_sentiment": p[1],
            "theme_ok": p[0] == g["gold_theme"], "sentiment_ok": p[1] == g["gold_sentiment"],
            "ambiguous": bool(g.get("ambiguous")),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n": 0, "metrics": {}, "rows": df}

    def agg(sub: pd.DataFrame) -> dict:
        n = len(sub)
        return {
            "n": n,
            "theme_acc": round(float(sub["theme_ok"].mean()), 3),
            "sentiment_acc": round(float(sub["sentiment_ok"].mean()), 3),
            "joint_acc": round(float((sub["theme_ok"] & sub["sentiment_ok"]).mean()), 3),
        }

    m_all = agg(df)
    clean = df[~df["ambiguous"]]
    m_clean = agg(clean) if len(clean) else {}
    m_all["theme_macro_f1"] = _macro_f1(df["gold_theme"].tolist(), df["pred_theme"].tolist(), THEME_CODES)
    m_all["sentiment_macro_f1"] = _macro_f1(df["gold_sentiment"].tolist(), df["pred_sentiment"].tolist(), SENTIMENTS)
    return {"n": len(df), "metrics": m_all, "clean": m_clean, "rows": df}


def preds_from_labels(label_df: pd.DataFrame) -> dict[tuple[str, int], tuple[str, str]]:
    out: dict[tuple[str, int], tuple[str, str]] = {}
    if label_df.empty:
        return out
    for r in label_df.itertuples(index=False):
        out[(r.platform, int(r.comment_id))] = (r.theme, r.sentiment)
    return out


def preds_from_mock(gold: list[dict]) -> dict[tuple[str, int], tuple[str, str]]:
    out = {}
    for g in gold:
        out[(g["platform"], int(g["comment_id"]))] = mock_llm.classify_one(g["content"])
    return out


def compare(gold: list[dict], labels_df: pd.DataFrame) -> dict:
    """同时算模型（labels_df）与关键词基线的分数 + 分歧样例。"""
    llm = score(gold, preds_from_labels(labels_df))
    base = score(gold, preds_from_mock(gold))
    return {"llm": llm, "baseline": base, "gold_n": len(gold)}


def disagreement_rows(scored: dict, max_rows: int = 12) -> pd.DataFrame:
    df = scored.get("rows")
    if df is None or df.empty:
        return pd.DataFrame()
    bad = df[~df["theme_ok"]].copy()
    if bad.empty:
        return pd.DataFrame()
    bad["gold_name"] = bad["gold_theme"].map(THEME_NAMES).fillna(bad["gold_theme"])
    bad["pred_name"] = bad["pred_theme"].map(THEME_NAMES).fillna(bad["pred_theme"])
    return bad.head(max_rows)
