# -*- coding: utf-8 -*-
"""标签输出校验：模型说什么不算数，校验层说了算。

规则：
- 只接受 JSON 对象 {"items":[...]}（或裸数组）
- id 必须在本次请求的 id 集合里，且不重复
- theme 必须在 taxonomy.THEME_CODES 里，sentiment 必须在 SENTIMENTS 里
- 不合格记录逐条丢弃并返回原因，调用方决定重试还是留空
"""
from __future__ import annotations

import json
import re
from typing import Any

from .taxonomy import SENTIMENTS, THEME_CODES


class LabelFormatError(ValueError):
    """整批输出不可解析（非 JSON、结构不对）。"""


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(raw: str) -> Any:
    """从模型文本里抠出 JSON（容忍代码块围栏、前后废话）。"""
    if not isinstance(raw, str):
        raise LabelFormatError("模型输出不是字符串")
    text = raw.strip()
    if not text:
        raise LabelFormatError("模型输出为空")
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # 兜底：从每个可能的起始括号位置试 raw_decode，取第一个能解析的
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    raise LabelFormatError(f"无法解析为 JSON：{text[:120]}")


def validate_records(payload: Any, expected_ids: list[int]) -> tuple[list[dict], list[str]]:
    """返回 (通过的记录, 问题列表)。

    payload 允许 {"items": [...]} 或直接 [...]; 记录形如 {"id", "theme", "sentiment"}。
    """
    if isinstance(payload, dict):
        items = payload.get("items")
    else:
        items = payload
    if not isinstance(items, list):
        raise LabelFormatError('JSON 结构应为 {"items":[...]} 或数组')

    expected = set(expected_ids)
    seen: set[int] = set()
    accepted: list[dict] = []
    problems: list[str] = []

    for idx, rec in enumerate(items):
        if not isinstance(rec, dict):
            problems.append(f"第 {idx + 1} 条不是对象")
            continue
        raw_id = rec.get("id")
        try:
            cid = int(raw_id)
        except (TypeError, ValueError):
            problems.append(f"第 {idx + 1} 条 id 不是整数：{raw_id!r}")
            continue
        if cid not in expected:
            problems.append(f"id={cid} 不在本次请求里")
            continue
        if cid in seen:
            problems.append(f"id={cid} 重复返回")
            continue
        theme = str(rec.get("theme", "")).strip().lower()
        sentiment = str(rec.get("sentiment", "")).strip().lower()
        if theme not in THEME_CODES:
            problems.append(f"id={cid} 主题不在体系内：{theme!r}")
            continue
        if sentiment not in SENTIMENTS:
            problems.append(f"id={cid} 情感不合法：{sentiment!r}")
            continue
        seen.add(cid)
        accepted.append({"id": cid, "theme": theme, "sentiment": sentiment})

    missing = sorted(expected - seen)
    if missing:
        problems.append(f"缺少 {len(missing)} 条：{missing[:8]}")
    return accepted, problems
