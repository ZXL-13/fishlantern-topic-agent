# -*- coding: utf-8 -*-
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def tiny_db(tmp_path):
    """极简评论库：两张评论表各 3 条，用于跑通标注/统计。"""
    import sqlite3

    p = tmp_path / "tiny.db"
    con = sqlite3.connect(str(p))
    for table in ("douyin_comments", "xhs_comments"):
        con.execute(f"""CREATE TABLE {table} (id INTEGER PRIMARY KEY, content TEXT, comment_time TEXT,
                       like_count INTEGER, reply_count INTEGER, ip_region TEXT, is_reply INTEGER)""")
    con.executemany("INSERT INTO douyin_comments VALUES (?,?,?,?,?,?,?)", [
        (1, "好漂亮啊，非遗传承！", "2025-02-01 10:00:00", 10, 2, "安徽", 0),
        (2, "请问门票多少钱", "2025-02-02 10:00:00", 1, 0, "江苏", 0),
        (3, "[赞][赞]", "2025-02-03 10:00:00", 0, 0, None, 0),
    ])
    con.executemany("INSERT INTO xhs_comments VALUES (?,?,?,?,?,?,?)", [
        (1, "商业化太严重了，不推荐去", "2025-02-04 10:00:00", 5, 1, "安徽", 0),
        (2, "想去现场看鱼灯打卡", "2025-02-05 10:00:00", 3, 0, "浙江", 0),
        (3, "", "2025-02-06 10:00:00", 0, 0, None, 0),
    ])
    con.commit()
    con.close()
    return p
