# -*- coding: utf-8 -*-
import pandas as pd

from app import insights, metrics, report
from app.taxonomy import THEME_NAMES


def _mini_merged():
    rows = [
        ("douyin", 1, "好漂亮", "2025-02-01", 5, "craft", "positive"),
        ("douyin", 2, "怎么买", "2025-02-02", 1, "commerce", "neutral"),
        ("douyin", 3, "[赞]", "2025-02-03", 0, "other", "neutral"),
        ("xhs", 1, "商业化太重", "2025-02-04", 9, "concern", "negative"),
        ("xhs", 2, "门票多少钱", "2025-02-05", 2, "info", "neutral"),
        ("xhs", 3, "想去打卡", "2025-02-06", 3, "travel", "positive"),
        ("xhs", 4, "未标注", "2025-02-07", 0, None, None),
    ]
    return pd.DataFrame(rows, columns=["platform", "comment_id", "content", "comment_time",
                                       "like_count", "theme", "sentiment"])


def test_summarize_counts_and_shares():
    f = insights.summarize(_mini_merged())
    assert f["n_comments"] == 7
    assert f["n_labeled"] == 6
    assert f["coverage"] == 85.7
    assert f["theme_counts"]["craft"] == 1
    assert f["sentiment_counts"]["negative"] == 1
    assert len(insights.labeled_only(_mini_merged())) == 6
    assert f["peak_month"]["month"] == "2025-02"
    # 负面里 concern 占 100%
    assert f["negative_by_theme"][0]["code"] == "concern"
    assert f["negative_by_theme"][0]["share_of_negative"] == 100.0


def test_tables_shapes():
    m = _mini_merged()
    tt = insights.theme_table(m)
    st = insights.sentiment_table(m)
    assert list(tt.columns) == ["抖音", "小红书"]
    assert tt.loc[THEME_NAMES["craft"], "抖音"] == 1
    assert list(st.columns) == ["正面", "中性", "负面"]


def test_facts_to_text_has_numbers_and_template_passes_check():
    f = insights.summarize(_mini_merged())
    ft = insights.facts_to_text(f)
    assert "6" in ft and "85.7" in ft
    md = report.template_report(f)
    assert md
    res = report.check_numbers(md, ft)
    assert res["ok"], res


def test_check_numbers_flags_invented_numbers():
    facts = "已标注 6 条，占 85.7%。"
    res = report.check_numbers("共 6 条，占 85.7%，另有 12.3% 来自建模。", facts)
    assert not res["ok"]
    assert res["unknown"] == ["12.3"]


def test_generate_report_without_key_falls_back_to_template(monkeypatch):
    from app import llm as llm_mod

    f = insights.summarize(_mini_merged())
    monkeypatch.setattr(llm_mod.LLMConfig, "from_env",
                        classmethod(lambda cls: cls(api_key="")))
    res = report.generate_report(f)
    assert res["source"] == "template"
    assert res["markdown"]
    assert res["check"]["ok"]


def test_gold_set_valid():
    gold = metrics.load_gold()
    assert len(gold) == 60
    assert sum(g["ambiguous"] for g in gold) == 4
    for g in gold:
        assert g["gold_theme"] in THEME_NAMES
        assert g["gold_sentiment"] in {"positive", "neutral", "negative"}


def test_score_perfect_preds_and_macro_f1():
    gold = metrics.load_gold()
    preds = {(g["platform"], int(g["comment_id"])): (g["gold_theme"], g["gold_sentiment"]) for g in gold}
    res = metrics.score(gold, preds)
    assert res["metrics"]["theme_acc"] == 1.0
    assert res["metrics"]["sentiment_acc"] == 1.0
    assert res["metrics"]["theme_macro_f1"] == 1.0
    # 关键词基线明显低于满分，但结果确定可复现
    base = metrics.score(gold, metrics.preds_from_mock(gold))
    assert base["metrics"]["joint_acc"] < 1.0
    assert not metrics.disagreement_rows(base).empty
