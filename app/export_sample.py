# -*- coding: utf-8 -*-
"""把全量标签抽样成「样例库对应的标签」，用于随仓库发布（不暴露全量数据）。

用法：python -m app.export_sample
匹配方式：按 (platform, content_hash) 对齐。样例库的 comment_id 与全量库不同，不能直接按 id 关联。
"""
from __future__ import annotations

from pathlib import Path

from . import store


def export(sample_db: str | Path = store.SAMPLE_DB,
           full_labels: str | Path = store.FULL_LABELS,
           out: str | Path = store.SAMPLE_LABELS) -> int:
    sample = store.load_comments(sample_db)
    labels = store.load_labels(full_labels)
    if labels.empty:
        raise SystemExit("全量标签库为空，先运行 python -m app.labeler")
    # 同一内容可能有多条标签，取众数（并列取先出现）
    best = (labels.groupby(["platform", "content_hash", "theme", "sentiment"])
            .size().reset_index(name="n")
            .sort_values(["platform", "content_hash", "n"], ascending=[True, True, False])
            .drop_duplicates(["platform", "content_hash"]))
    m = sample.merge(best[["platform", "content_hash", "theme", "sentiment"]],
                     on=["platform", "content_hash"], how="left")
    miss = int(m["theme"].isna().sum())
    m = m.dropna(subset=["theme"])
    rows = [
        {"platform": r.platform, "comment_id": int(r.comment_id), "content_hash": r.content_hash,
         "theme": r.theme, "sentiment": r.sentiment}
        for r in m.itertuples()
    ]
    Path(out).unlink(missing_ok=True)
    n = store.save_labels(out, rows, method="llm", model="deepseek-flash")
    print(f"样例标签已导出：{n} 条（未匹配 {miss} 条）→ {out}")
    return n


if __name__ == "__main__":
    export()
