# -*- coding: utf-8 -*-
"""连通性自检：用一条示例评论走一遍真实模型 + 校验层。"""
from __future__ import annotations

from . import llm
from .taxonomy import SENTIMENT_NAMES, THEME_NAMES


def main() -> None:
    client = llm.LLMClient()
    cfg = client.config
    print(f"model={cfg.model} base_url={cfg.base_url} key={'已配置' if cfg.available else '未配置'}")
    if not cfg.available:
        raise SystemExit("未配置 DEEPSEEK_API_KEY，无法自检。")
    text = "请问鱼灯表演到几点结束？需要买票吗？"
    recs, res = client.classify([{"id": 1, "text": text}])
    rec = recs[0]
    print("评论：", text)
    print(f"模型标签：{THEME_NAMES[rec['theme']]}（{rec['theme']}）/ {SENTIMENT_NAMES[rec['sentiment']]}（{rec['sentiment']}）")
    print(f"tokens：输入 {res.prompt_tokens}，输出 {res.completion_tokens}")


if __name__ == "__main__":
    main()
