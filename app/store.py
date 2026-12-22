# -*- coding: utf-8 -*-
"""数据存取：评论库（只读）+ 标签库（可写）。"""
from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FULL_DB = DATA_DIR / "fishlantern.db"
SAMPLE_DB = DATA_DIR / "sample.db"
FULL_LABELS = DATA_DIR / "labels.db"
SAMPLE_LABELS = DATA_DIR / "labels_sample.db"

PLATFORM_NAMES = {"douyin": "抖音", "xhs": "小红书"}

LABELS_SCHEMA = """
CREATE TABLE IF NOT EXISTS labels (
    platform TEXT NOT NULL,
    comment_id INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    theme TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    method TEXT NOT NULL DEFAULT 'llm',
    model TEXT,
    created_at TEXT NOT NULL,
    PRIMARY KEY (platform, comment_id)
);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model TEXT,
    n_items INTEGER,
    ok INTEGER NOT NULL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    latency_ms INTEGER DEFAULT 0,
    error TEXT
);
"""


def resolve_db(path: str | Path | None = None) -> Path:
    """指定优先；否则全量库存在用全量，否则用样例库。"""
    if path:
        return Path(path)
    return FULL_DB if FULL_DB.exists() else SAMPLE_DB


def content_hash(platform: str, content: str | None) -> str:
    return hashlib.sha1(f"{platform}:{(content or '').strip()}".encode("utf-8")).hexdigest()[:16]


def load_comments(db_path: str | Path | None = None) -> pd.DataFrame:
    """读取抖音 + 小红书评论，统一成一张表（只读连接，库文件不存在时报错）。"""
    p = resolve_db(db_path)
    if not p.exists():
        raise FileNotFoundError(f"找不到评论库：{p}")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        parts = []
        for platform, table in (("douyin", "douyin_comments"), ("xhs", "xhs_comments")):
            df = pd.read_sql_query(
                f"SELECT id AS comment_id, content, comment_time, like_count, reply_count, ip_region, is_reply FROM {table}",
                con,
            )
            df.insert(0, "platform", platform)
            parts.append(df)
    finally:
        con.close()
    out = pd.concat(parts, ignore_index=True)
    out["content"] = out["content"].fillna("")
    out["content_hash"] = [content_hash(pf, c) for pf, c in zip(out["platform"], out["content"])]
    return out


def connect_labels(path: str | Path) -> sqlite3.Connection:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p))
    con.executescript(LABELS_SCHEMA)
    return con


def save_labels(path: str | Path, rows: list[dict], method: str = "llm", model: str = "") -> int:
    if not rows:
        return 0
    now = datetime.now().isoformat(timespec="seconds")
    con = connect_labels(path)
    try:
        con.executemany(
            "INSERT OR REPLACE INTO labels(platform, comment_id, content_hash, theme, sentiment, method, model, created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [
                (r["platform"], int(r["comment_id"]), r["content_hash"], r["theme"], r["sentiment"], method, model, now)
                for r in rows
            ],
        )
        con.commit()
        return len(rows)
    finally:
        con.close()


def log_call(
    path: str | Path,
    model: str,
    n_items: int,
    ok: bool,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    latency_ms: int = 0,
    error: str = "",
) -> None:
    con = connect_labels(path)
    try:
        con.execute(
            "INSERT INTO calls(ts, model, n_items, ok, prompt_tokens, completion_tokens, latency_ms, error) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), model, n_items, int(ok),
             int(prompt_tokens), int(completion_tokens), int(latency_ms), (error or "")[:300]),
        )
        con.commit()
    finally:
        con.close()


def load_labels(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["platform", "comment_id", "content_hash", "theme", "sentiment", "method", "model", "created_at"])
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        return pd.read_sql_query("SELECT * FROM labels", con)
    finally:
        con.close()


def load_calls(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["id", "ts", "model", "n_items", "ok", "prompt_tokens",
                                     "completion_tokens", "latency_ms", "error"])
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        return pd.read_sql_query("SELECT * FROM calls ORDER BY id", con)
    finally:
        con.close()


def merge_comments_labels(comments: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """按 (platform, comment_id) 左连接标签；未标注的 theme/sentiment 为 NaN。"""
    if labels.empty:
        out = comments.copy()
        out["theme"] = None
        out["sentiment"] = None
        return out
    lab = labels[["platform", "comment_id", "theme", "sentiment"]]
    out = comments.merge(lab, on=["platform", "comment_id"], how="left")
    return out
