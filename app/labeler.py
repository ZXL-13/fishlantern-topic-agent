# -*- coding: utf-8 -*-
"""批量打标：缓存（跳过已标注）、断点续跑、并发请求、失败重试、调用统计。

用法：
    python -m app.labeler --db data/fishlantern.db --out data/labels.db
    python -m app.labeler --mock            # 用关键词基线填一份，用于对照
"""
from __future__ import annotations

import argparse
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import llm as llm_mod
from . import mock_llm, store
from .validator import LabelFormatError

_print_lock = threading.Lock()


def make_batch_id_map(batch: list[dict]) -> list[dict]:
    """把一批评论映射成「局部 id」的请求项，避免抖音/小红书 id 撞车。"""
    return [{"id": i + 1, "text": str(r["content"])[:200]} for i, r in enumerate(batch)]


def pending_rows(comments, labels_df) -> list[dict]:
    done = set()
    if not labels_df.empty:
        done = set(zip(labels_df["platform"], labels_df["comment_id"].astype(int)))
    rows = []
    for r in comments.itertuples(index=False):
        if (r.platform, int(r.comment_id)) not in done:
            rows.append({
                "platform": r.platform,
                "comment_id": int(r.comment_id),
                "content": r.content or "",
                "content_hash": r.content_hash,
            })
    return rows


def chunked(seq: list, size: int):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _classify_one_batch(client, batch: list[dict], retries: int, mock: bool):
    """调用模型（或 mock）标注一批。返回 (labels_rows, stat dict)。"""
    req_items = make_batch_id_map(batch)
    last_err = ""
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            if mock:
                records = mock_llm.classify(req_items)
                usage = {"prompt_tokens": 0, "completion_tokens": 0}
            else:
                records, res = client.classify(req_items)
                usage = {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens}
            latency = int((time.time() - t0) * 1000)
            rows = _map_back(batch, records)
            stat = {"ok": True, "n_items": len(batch), "n_out": len(rows), "latency_ms": latency,
                    "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
                    "error": ""}
            if len(rows) < len(batch):
                stat["ok"] = False
                stat["error"] = f"只返回 {len(rows)}/{len(batch)} 条"
            return rows, stat
        except LabelFormatError as exc:
            last_err = f"格式错误：{exc}"
        except ValueError as exc:  # 校验层问题（缺条/非法标签）
            last_err = f"校验未通过：{exc}"
        except llm_mod.LLMError as exc:
            last_err = f"调用失败：{exc}"
        if attempt < retries:
            time.sleep(1.0 * (attempt + 1))
    return [], {"ok": False, "n_items": len(batch), "n_out": 0,
                "latency_ms": 0, "prompt_tokens": 0, "completion_tokens": 0, "error": last_err[:250]}


def _map_back(batch: list[dict], records: list[dict]) -> list[dict]:
    out = []
    for rec in records:
        idx = int(rec["id"]) - 1
        if idx < 0 or idx >= len(batch):
            continue
        src = batch[idx]
        out.append({
            "platform": src["platform"],
            "comment_id": src["comment_id"],
            "content_hash": src["content_hash"],
            "theme": rec["theme"],
            "sentiment": rec["sentiment"],
        })
    return out


def run_labeling(
    db_path: str | Path | None = None,
    out_path: str | Path = store.FULL_LABELS,
    batch_size: int = 25,
    workers: int = 4,
    limit: int | None = None,
    retries: int = 2,
    mock: bool = False,
    verbose: bool = True,
) -> dict:
    """执行（或续跑）批量标注，返回统计。"""
    comments = store.load_comments(db_path)
    labels = store.load_labels(out_path)
    pending = pending_rows(comments, labels)
    if limit:
        pending = pending[:limit]
    total = len(pending)
    if not pending:
        if verbose:
            print(f"全部已标注（{len(labels)} 条），无需处理。")
        return {"labeled": len(labels), "new": 0, "failed_batches": 0, "calls": 0}

    client = llm_mod.LLMClient()
    if not mock and not client.config.available:
        raise SystemExit("未配置 DEEPSEEK_API_KEY（可先用 --mock 跑离线基线）")
    method = "mock" if mock else "llm"
    model = "keyword-baseline" if mock else client.config.model

    batches = list(chunked(pending, batch_size))
    new_rows = 0
    failed_batches = 0
    calls = 0
    t_start = time.time()

    if verbose:
        print(f"待标注 {total} 条，共 {len(batches)} 批，batch={batch_size}，workers={workers}，mode={method}")

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_classify_one_batch, client, b, retries, mock): b for b in batches}
        for fut in as_completed(futs):
            rows, stat = fut.result()
            calls += 1
            if rows:
                store.save_labels(out_path, rows, method=method, model=model)
                new_rows += len(rows)
            if not stat["ok"]:
                failed_batches += 1
            if not mock:
                store.log_call(out_path, model, stat["n_items"], stat["ok"], stat["prompt_tokens"],
                               stat["completion_tokens"], stat["latency_ms"], stat["error"])
            if verbose:
                with _print_lock:
                    print(f"  [{calls}/{len(batches)}] +{len(rows)} 条，失败批={failed_batches}，"
                          f"已标 {new_rows}/{total}，耗时 {time.time() - t_start:.0f}s"
                          + (f"｜{stat['error']}" if not stat["ok"] else ""))
    return {"labeled": len(store.load_labels(out_path)), "new": new_rows,
            "failed_batches": failed_batches, "calls": calls, "seconds": round(time.time() - t_start, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description="鱼灯评论主题标注（支持缓存续跑）")
    ap.add_argument("--db", default=None, help="评论库，默认全量库（不存在则样例库）")
    ap.add_argument("--out", default=str(store.FULL_LABELS), help="标签库输出路径")
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全部）")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--mock", action="store_true", help="用关键词基线，不调模型")
    args = ap.parse_args()
    stats = run_labeling(
        db_path=args.db, out_path=args.out, batch_size=args.batch_size,
        workers=args.workers, limit=args.limit or None, retries=args.retries, mock=args.mock,
    )
    print("完成：", stats)


if __name__ == "__main__":
    main()
