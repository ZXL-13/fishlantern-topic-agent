# -*- coding: utf-8 -*-
import pytest

from app import taxonomy
from app.validator import LabelFormatError, extract_json, validate_records


def test_taxonomy_codes_unique_and_complete():
    assert len(taxonomy.THEME_CODES) == len(set(taxonomy.THEME_CODES)) == 8
    assert set(taxonomy.SENTIMENTS) == {"positive", "neutral", "negative"}


def test_extract_json_plain_fenced_and_noisy():
    assert extract_json('{"items": []}') == {"items": []}
    assert extract_json('```json\n{"items":[{"id":1}]}\n```') == {"items": [{"id": 1}]}
    assert extract_json('好的：\n[{"id": 1}]\n希望有帮助') == [{"id": 1}]
    with pytest.raises(LabelFormatError):
        extract_json("完全不是 JSON")
    with pytest.raises(LabelFormatError):
        extract_json("")


def test_validate_accepts_good_records():
    payload = {"items": [
        {"id": 1, "theme": "craft", "sentiment": "positive"},
        {"id": 2, "theme": "INFO", "sentiment": "neutral"},
    ]}
    ok, problems = validate_records(payload, [1, 2])
    assert problems == []
    assert ok == [{"id": 1, "theme": "craft", "sentiment": "positive"},
                  {"id": 2, "theme": "info", "sentiment": "neutral"}]


def test_validate_rejects_bad_theme_sentiment_id_and_missing():
    payload = {"items": [
        {"id": 1, "theme": "made_up", "sentiment": "positive"},
        {"id": 2, "theme": "craft", "sentiment": "angry"},
        {"id": 99, "theme": "craft", "sentiment": "neutral"},
        {"id": 2, "theme": "craft", "sentiment": "neutral"},
    ]}
    ok, problems = validate_records(payload, [1, 2, 3])
    assert ok == [{"id": 2, "theme": "craft", "sentiment": "neutral"}]
    joined = "；".join(problems)
    assert "不在体系内" in joined and "情感不合法" in joined and "不在本次请求里" in joined
    assert "缺少 2 条" in joined  # id=1,3 缺失


def test_validate_bad_structure_raises():
    with pytest.raises(LabelFormatError):
        validate_records({"items": "nope"}, [1])
    with pytest.raises(LabelFormatError):
        validate_records({"foo": []}, [1])
