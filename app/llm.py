# -*- coding: utf-8 -*-
"""DeepSeek 客户端：批量打标 + 写洞察报告。

只依赖 requests；Key 从环境变量或 .env 读取，不写日志、不打印。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import requests

try:  # 可选依赖：没装也能跑（只是不自动加载 .env）
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

from .taxonomy import SYSTEM_PROMPT, build_user_prompt
from .validator import extract_json, validate_records


class LLMError(Exception):
    """模型调用失败（网络、鉴权、返回为空等）。"""


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    timeout: int = 60

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            base_url=(os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").rstrip("/"),
            model=os.getenv("DEEPSEEK_MODEL") or "deepseek-flash",
            timeout=int(os.getenv("DEEPSEEK_TIMEOUT") or 60),
        )

    @property
    def available(self) -> bool:
        return bool(self.api_key)


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage: dict = field(default_factory=dict)


class LLMClient:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()

    # ---------- 底层 ----------
    def _chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1200,
        json_mode: bool = False,
        thinking: bool = False,
    ) -> ChatResult:
        if not self.config.available:
            raise LLMError("未配置 DEEPSEEK_API_KEY")
        url = f"{self.config.base_url}/chat/completions"
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if not thinking:
            # deepseek-flash 默认先输出 reasoning_content，批处理场景会吃光 max_tokens 导致正文为空；
            # 标注/写报告都是规则明确的短输出，关掉思考更稳、更便宜。
            payload["thinking"] = {"type": "disabled"}
        try:
            resp = requests.post(
                url,
                json=payload,
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                timeout=self.config.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"请求失败：{exc}") from exc
        if resp.status_code != 200:
            raise LLMError(f"接口返回 {resp.status_code}：{resp.text[:200]}")
        try:
            body = resp.json()
            content = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"返回格式异常：{resp.text[:200]}") from exc
        usage = body.get("usage") or {}
        return ChatResult(
            content=content,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            usage=usage,
        )

    # ---------- 业务 ----------
    def classify(self, batch: list[dict]) -> tuple[list[dict], ChatResult]:
        """标注一批评论。返回 (通过校验的记录, 原始响应统计)。

        JSON 解析失败或结构不对会抛 LabelFormatError，由调用方决定重试。
        """
        res = self._chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(batch)},
            ],
            temperature=0.0,
            max_tokens=1600,
            json_mode=True,
        )
        payload = extract_json(res.content)
        records, problems = validate_records(payload, [int(x["id"]) for x in batch])
        if problems:
            # 把问题挂在异常上，方便调用方记录/重试
            err = ValueError("；".join(problems[:6]))
            err.records = records  # type: ignore[attr-defined]
            err.result = res  # type: ignore[attr-defined]
            raise err
        return records, res

    def write_report(self, facts_text: str) -> ChatResult:
        """只根据给定统计事实写洞察报告，不允许自由发挥数字。"""
        prompt = REPORT_USER_PROMPT.format(facts=facts_text)
        return self._chat(
            [
                {"role": "system", "content": REPORT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=1500,
            json_mode=False,
        )


REPORT_SYSTEM_PROMPT = (
    "你是严谨的数据分析助理。只使用用户提供的统计事实写作，"
    "禁止编造事实里没有的数字、比例、原因或外部知识。"
    "每个数字都必须能在事实原文中找到；找不到就不写。"
    "语气客观、简洁，输出 Markdown 小标题。"
)

REPORT_USER_PROMPT = """下面是统计脚本从已标注评论里算出来的事实（数字均为全量/标注覆盖范围，已注明口径）。请写一份中文洞察报告，包含 4 个部分：
### 一、核心发现（3 条，每条一句判断 + 引用一个事实数字）
### 二、平台与主题差异（抖音 vs 小红书对比）
### 三、风险与机会（负面/争议集中在哪里）
### 四、可执行建议（2-3 条，每条注明依据哪个统计）

要求：
1. 只能引用事实里出现过的数字；不要自己加减乘除出新数字。
2. 不要写“数据表明”“可能因为”这类没有依据的因果推断，改为“从……看”或“下一步可验证”。
3. 不超过 450 字。

【统计事实】
{facts}
"""
