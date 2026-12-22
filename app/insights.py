# -*- coding: utf-8 -*-
"""确定性统计：所有数字都在这里算出来，报告只允许引用这些数字。"""
from __future__ import annotations

from typing import Any

import pandas as pd

from .taxonomy import SENTIMENT_NAMES, THEME_NAMES, THEMES
from .store import PLATFORM_NAMES

THEME_ORDER = [t[0] for t in THEMES]


def labeled_only(merged: pd.DataFrame) -> pd.DataFrame:
    return merged.dropna(subset=["theme", "sentiment"]).copy()


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 1) if d else 0.0


def summarize(merged: pd.DataFrame) -> dict[str, Any]:
    """输入合并表（未标注的行 theme 为 NaN），输出报告与页面要用的事实字典。"""
    total = len(merged)
    m = labeled_only(merged)
    n = len(m)
    facts: dict[str, Any] = {
        "n_comments": total,
        "n_labeled": n,
        "coverage": _pct(n, total),
    }
    if n == 0:
        return facts

    times = pd.to_datetime(m["comment_time"], errors="coerce").dropna()
    facts["time_start"] = times.min().strftime("%Y-%m-%d") if len(times) else ""
    facts["time_end"] = times.max().strftime("%Y-%m-%d") if len(times) else ""

    # 平台分布
    plat = m["platform"].value_counts().to_dict()
    facts["platform_counts"] = {PLATFORM_NAMES[k]: int(v) for k, v in plat.items()}
    facts["platform_share"] = {PLATFORM_NAMES[k]: _pct(int(v), n) for k, v in plat.items()}

    # 主题分布
    tc = m["theme"].value_counts()
    facts["theme_counts"] = {k: int(tc.get(k, 0)) for k in THEME_ORDER}
    facts["theme_share"] = {k: _pct(int(tc.get(k, 0)), n) for k in THEME_ORDER}
    facts["top_themes"] = [
        {"code": k, "name": THEME_NAMES[k], "count": int(tc[k]), "share": _pct(int(tc[k]), n)}
        for k in tc.index[:3]
    ]

    # 情感分布
    sc = m["sentiment"].value_counts()
    facts["sentiment_counts"] = {k: int(sc.get(k, 0)) for k in SENTIMENT_NAMES}
    facts["sentiment_share"] = {k: _pct(int(sc.get(k, 0)), n) for k in SENTIMENT_NAMES}

    # 分平台主题 Top 与差异
    by_plat: dict[str, Any] = {}
    for pf, g in m.groupby("platform"):
        name = PLATFORM_NAMES.get(pf, pf)
        vc = g["theme"].value_counts(normalize=True) * 100
        top = g["theme"].value_counts().head(3)
        by_plat[name] = {
            "n": int(len(g)),
            "top_themes": [
                {"code": k, "name": THEME_NAMES[k], "count": int(v), "share": round(float(vc.get(k, 0)), 1)}
                for k, v in top.items()
            ],
        }
    facts["by_platform"] = by_plat

    # 主题 × 情感：每主题负面率，负面里主题占比
    neg = m[m["sentiment"] == "negative"]
    neg_by_theme = neg["theme"].value_counts()
    facts["negative_total"] = int(len(neg))
    facts["negative_by_theme"] = [
        {
            "code": k,
            "name": THEME_NAMES[k],
            "count": int(v),
            "share_of_negative": _pct(int(v), len(neg)),
            "negative_rate_within_theme": _pct(int(v), int(tc.get(k, 0))),
        }
        for k, v in neg_by_theme.head(3).items()
    ]

    # 时间：评论最多的月份
    if len(times):
        months = pd.to_datetime(m.loc[times.index, "comment_time"], errors="coerce").dt.strftime("%Y-%m").value_counts()
        top_month = str(months.index[0])
        facts["peak_month"] = {"month": top_month, "count": int(months.iloc[0]),
                               "share": _pct(int(months.iloc[0]), n)}

    # 每个主题点赞最高的 1-2 条代表评论（用于页面展示，不进报告数字）
    reps: dict[str, list[dict]] = {}
    for code in THEME_ORDER:
        g = m[m["theme"] == code].copy()
        g["like_count"] = pd.to_numeric(g["like_count"], errors="coerce").fillna(0).astype(int)
        top = g.sort_values("like_count", ascending=False).head(2)
        reps[code] = [
            {"platform": PLATFORM_NAMES.get(r.platform, r.platform), "content": str(r.content)[:120],
             "like_count": int(r.like_count)}
            for r in top.itertuples()
        ]
    facts["representatives"] = reps
    return facts


def theme_table(merged: pd.DataFrame) -> pd.DataFrame:
    """主题 × 平台计数表（页面画图用）。"""
    m = labeled_only(merged)
    if m.empty:
        return pd.DataFrame()
    t = m.pivot_table(index="theme", columns="platform", values="comment_id", aggfunc="count", fill_value=0)
    for pf in ("douyin", "xhs"):
        if pf not in t.columns:
            t[pf] = 0
    t = t[["douyin", "xhs"]]
    t.index = [THEME_NAMES.get(i, i) for i in t.index]
    t.columns = [PLATFORM_NAMES.get(c, c) for c in t.columns]
    return t.reindex([THEME_NAMES[c] for c in THEME_ORDER]).fillna(0).astype(int)


def sentiment_table(merged: pd.DataFrame) -> pd.DataFrame:
    m = labeled_only(merged)
    if m.empty:
        return pd.DataFrame()
    t = m.pivot_table(index="theme", columns="sentiment", values="comment_id", aggfunc="count", fill_value=0)
    for s in SENTIMENT_NAMES:
        if s not in t.columns:
            t[s] = 0
    t = t[list(SENTIMENT_NAMES)]
    t.index = [THEME_NAMES.get(i, i) for i in t.index]
    t.columns = [SENTIMENT_NAMES[c] for c in t.columns]
    return t.reindex([THEME_NAMES[c] for c in THEME_ORDER]).fillna(0).astype(int)


def facts_to_text(facts: dict[str, Any]) -> str:
    """把事实字典转成给模型看的纯文本（报告 Prompt 与页面共用）。"""
    if not facts or not facts.get("n_labeled"):
        return "暂无已标注数据。"
    lines = [
        f"数据范围：{facts['time_start']} 至 {facts['time_end']}；评论总数 {facts['n_comments']} 条，"
        f"已标注 {facts['n_labeled']} 条，覆盖率 {facts['coverage']}%。",
    ]
    pc = facts.get("platform_counts", {})
    ps = facts.get("platform_share", {})
    lines.append("平台分布：" + "；".join(f"{k} {pc[k]} 条（{ps[k]}%）" for k in pc) + "。")
    lines.append("主题分布（占已标注）：" + "；".join(
        f"{THEME_NAMES[c]} {facts['theme_counts'][c]} 条（{facts['theme_share'][c]}%）" for c in THEME_ORDER) + "。")
    ss = facts.get("sentiment_share", {})
    sc = facts.get("sentiment_counts", {})
    lines.append("情感分布：" + "；".join(f"{SENTIMENT_NAMES[k]} {sc[k]} 条（{ss[k]}%）" for k in SENTIMENT_NAMES) + "。")
    for name, info in facts.get("by_platform", {}).items():
        tops = "；".join(f"{x['name']} {x['count']} 条（{x['share']}%）" for x in info["top_themes"])
        lines.append(f"{name}（{info['n']} 条）Top 主题：{tops}。")
    negs = facts.get("negative_by_theme", [])
    if negs:
        lines.append(f"负面评论共 {facts['negative_total']} 条，其中主题分布：" + "；".join(
            f"{x['name']} {x['count']} 条（占负面 {x['share_of_negative']}%，该主题内负面率 {x['negative_rate_within_theme']}%）"
            for x in negs) + "。")
    pm = facts.get("peak_month")
    if pm:
        lines.append(f"评论最多的月份：{pm['month']}，{pm['count']} 条（占 {pm['share']}%）。")
    return "\n".join(lines)
