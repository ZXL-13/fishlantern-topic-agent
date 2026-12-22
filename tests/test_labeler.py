# -*- coding: utf-8 -*-
from pathlib import Path

from app import labeler, store


def test_pilot_labeling_mock_and_resume(tiny_db, tmp_path):
    out = tmp_path / "labels.db"
    stats = labeler.run_labeling(db_path=tiny_db, out_path=out, batch_size=2, workers=2,
                                 mock=True, verbose=False)
    assert stats["new"] == 6
    assert stats["failed_batches"] == 0
    labels = store.load_labels(out)
    assert len(labels) == 6
    assert set(labels["method"]) == {"mock"}
    assert set(labels["theme"]) <= {"craft", "culture", "travel", "info", "commerce", "concern", "emotion", "other"}

    # 再跑一次：全部命中缓存，不再新增
    again = labeler.run_labeling(db_path=tiny_db, out_path=out, batch_size=2, workers=2,
                                 mock=True, verbose=False)
    assert again["new"] == 0
    assert again["calls"] == 0


def test_make_batch_id_map_uses_local_ids():
    batch = [{"platform": "douyin", "comment_id": 999, "content": "好漂亮"},
             {"platform": "xhs", "comment_id": 999, "content": "想去打卡"}]
    items = labeler.make_batch_id_map(batch)
    assert items == [{"id": 1, "text": "好漂亮"}, {"id": 2, "text": "想去打卡"}]


def test_map_back_restores_platform_and_comment_id():
    batch = [
        {"platform": "douyin", "comment_id": 7, "content_hash": "h7", "content": "a"},
        {"platform": "xhs", "comment_id": 7, "content_hash": "h7x", "content": "b"},
    ]
    rows = labeler._map_back(batch, [{"id": 2, "theme": "travel", "sentiment": "positive"},
                                     {"id": 1, "theme": "craft", "sentiment": "positive"}])
    got = {(r["platform"], r["comment_id"]): r["theme"] for r in rows}
    assert got == {("xhs", 7): "travel", ("douyin", 7): "craft"}
    assert rows[0]["content_hash"] == "h7x"


def test_pending_rows_skips_labeled():
    import pandas as pd

    comments = pd.DataFrame([
        {"platform": "douyin", "comment_id": 1, "content": "a", "content_hash": "h1"},
        {"platform": "douyin", "comment_id": 2, "content": "b", "content_hash": "h2"},
    ])
    labels = pd.DataFrame([{"platform": "douyin", "comment_id": 1, "theme": "other", "sentiment": "neutral"}])
    pend = labeler.pending_rows(comments, labels)
    assert [r["comment_id"] for r in pend] == [2]
