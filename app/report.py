# -*- coding: utf-8 -*-
"""洞察报告：事实 → 模型写报告 → 数字校验；失败或无 Key 时退回模板。"""
from __future__ import annotations

import re
from typing import Any

from . import llm as llm_mod
from .insights import facts_to_text

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _norm(tok: str) -> str:
    return tok.rstrip("%").replace(",", "")


def allowed_numbers(facts_text: str) -> set[str]:
    return {_norm(t) for t in _NUM_RE.findall(facts_text)}


def check_numbers(report: str, facts_text: str) -> dict[str, Any]:
    """报告里出现的数字必须能在事实文本里找到（1-4 视为列表序号放行）。"""
    allowed = allowed_numbers(facts_text) | {"1", "2", "3", "4"}
    found = [_norm(t) for t in _NUM_RE.findall(report or "")]
    unknown = sorted({t for t in found if t not in allowed})
    return {"ok": not unknown, "unknown": unknown, "checked": len(found)}


def template_report(facts: dict[str, Any]) -> str:
    """不依赖模型的兜底报告：所有句子都直接由统计数字拼出来。"""
    if not facts or not facts.get("n_labeled"):
        return "暂无已标注数据，先运行标注脚本。"
    top = facts.get("top_themes", [])
    negs = facts.get("negative_by_theme", [])
    pm = facts.get("peak_month") or {}
    bp = facts.get("by_platform", {})
    lines = ["### 一、核心发现"]
    lines.append(f"- 已标注 {facts['n_labeled']} 条评论（覆盖率 {facts['coverage']}%），"
                 f"占比最高的主题是 {top[0]['name']}：{top[0]['count']} 条（{top[0]['share']}%）。")
    if len(top) > 1:
        second = f"{top[1]['name']}（{top[1]['count']} 条，{top[1]['share']}%）"
        if len(top) > 2:
            second += f" 与 {top[2]['name']}（{top[2]['count']} 条，{top[2]['share']}%）"
        lines.append(f"- 其后是 {second}。")
    lines.append(f"- 情感：正面 {facts['sentiment_counts']['positive']} 条（{facts['sentiment_share']['positive']}%）、"
                 f"中性 {facts['sentiment_share']['neutral']}%、负面 {facts['sentiment_counts']['negative']} 条（{facts['sentiment_share']['negative']}%）。")
    lines.append("### 二、平台与主题差异")
    for name, info in bp.items():
        t = info["top_themes"][0]
        lines.append(f"- {name}（{info['n']} 条）第一主题：{t['name']}，{t['count']} 条（{t['share']}%）。")
    lines.append("### 三、风险与机会")
    if negs:
        n0 = negs[0]
        lines.append(f"- 负面评论共 {facts['negative_total']} 条，最集中的主题是 {n0['name']}："
                     f"{n0['count']} 条（占负面 {n0['share_of_negative']}%，该主题内负面率 {n0['negative_rate_within_theme']}%）。")
    if pm:
        lines.append(f"- 评论最多的月份是 {pm['month']}：{pm['count']} 条（占 {pm['share']}%），传播有明显节点性。")
    lines.append("### 四、可执行建议")
    if negs:
        lines.append(f"- 优先回应「{negs[0]['name']}」类负面反馈（占负面 {negs[0]['share_of_negative']}%），"
                     "用透明信息或现场改进降低争议。")
    lines.append(f"- 内容与活动排期跟随 {top[0]['name'] if top else '头部主题'} 的高关注度，"
                 f"在 {pm.get('month', '高互动月份')} 前提前布好预约与接待信息。")
    return "\n".join(lines)


def generate_report(facts: dict[str, Any], client: llm_mod.LLMClient | None = None) -> dict[str, Any]:
    """生成报告，返回 {markdown, source, error, check}。"""
    ft = facts_to_text(facts)
    if not facts or not facts.get("n_labeled"):
        return {"markdown": "暂无已标注数据。", "source": "none", "error": "", "check": None}
    client = client or llm_mod.LLMClient()
    if client.config.available:
        try:
            res = client.write_report(ft)
            md = res.content.strip()
            if md:
                return {"markdown": md, "source": "llm", "error": "",
                        "check": check_numbers(md, ft)}
            err = "模型返回为空"
        except Exception as exc:  # 网络/鉴权/格式异常都退回模板，页面不能空
            err = str(exc)
    else:
        err = "未配置 DEEPSEEK_API_KEY"
    md = template_report(facts)
    return {"markdown": md, "source": "template", "error": err, "check": check_numbers(md, ft)}
