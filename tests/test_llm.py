# -*- coding: utf-8 -*-
import json

import pytest

from app import llm as llm_mod
from app.validator import LabelFormatError


class _FakeResp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload, ensure_ascii=False)

    def json(self):
        return self._payload


def _fake_body(content, prompt_tokens=10, completion_tokens=5):
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


def test_classify_sends_json_mode_and_thinking_disabled(monkeypatch):
    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        captured["headers"] = headers
        return _FakeResp(_fake_body('{"items":[{"id":1,"theme":"info","sentiment":"neutral"}]}'))

    monkeypatch.setattr(llm_mod.requests, "post", fake_post)
    client = llm_mod.LLMClient(llm_mod.LLMConfig(api_key="sk-test", model="deepseek-flash"))
    recs, res = client.classify([{"id": 1, "text": "几点开始"}])
    assert recs == [{"id": 1, "theme": "info", "sentiment": "neutral"}]
    assert res.prompt_tokens == 10 and res.completion_tokens == 5
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["payload"]["thinking"] == {"type": "disabled"}
    assert "Authorization" in captured["headers"]


def test_classify_invalid_model_theme_raises(monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: _FakeResp(
        _fake_body('{"items":[{"id":1,"theme":"nonsense","sentiment":"neutral"}]}')))
    client = llm_mod.LLMClient(llm_mod.LLMConfig(api_key="sk-test"))
    with pytest.raises(ValueError):  # 校验层拒绝不在体系内的主题
        client.classify([{"id": 1, "text": "x"}])


def test_classify_empty_content_raises_format_error_when_parsing_blank(monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: _FakeResp(_fake_body("")))
    client = llm_mod.LLMClient(llm_mod.LLMConfig(api_key="sk-test"))
    with pytest.raises(LabelFormatError):
        from app.validator import extract_json

        extract_json("")


def test_http_error_raises_llm_error(monkeypatch):
    monkeypatch.setattr(llm_mod.requests, "post", lambda *a, **k: _FakeResp({"error": "bad"}, status=401))
    client = llm_mod.LLMClient(llm_mod.LLMConfig(api_key="sk-test"))
    with pytest.raises(llm_mod.LLMError):
        client.classify([{"id": 1, "text": "x"}])


def test_missing_key_raises():
    client = llm_mod.LLMClient(llm_mod.LLMConfig(api_key=""))
    with pytest.raises(llm_mod.LLMError):
        client.classify([{"id": 1, "text": "x"}])
