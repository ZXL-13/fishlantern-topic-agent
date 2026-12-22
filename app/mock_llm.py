# -*- coding: utf-8 -*-
"""离线关键词基线：没有 Key 时的兜底打标器，也是评测里的对照基线。

刻意写得朴素（关键词命中 + 优先级），用来证明“模型比规则强在哪、规则在哪些主题上并不差”。
"""
from __future__ import annotations

# 顺序即优先级：越靠前越优先
RULES: list[tuple[str, list[str]]] = [
    ("concern", ["商业化", "太商业", "变味", "过度开发", "同质化", "不值", "太贵", "坑", "失望",
                 "别去", "不建议", "吐槽", "乱收费", "人太多", "太挤", "堵车", "差评", "避雷"]),
    ("info", ["几点", "什么时候", "时间", "在哪", "哪里", "地址", "门票", "买票", "预约", "场次",
              "演出", "表演", "怎么去", "路线", "开放", "收费吗", "要票", "哪天", "几号",
              "停车场", "位置", "多久", "可以带", "能带"]),
    ("commerce", ["哪里买", "链接", "多少钱", "价格", "淘宝", "拼多多", "文创", "周边", "店铺",
                  "小店", "下单", "包邮", "团购", "拉群", "私我", "丝我", "代购", "同款"]),
    ("travel", ["想去", "打卡", "现场", "拍照", "机位", "住宿", "民宿", "住哪", "吃饭", "攻略",
                "人多", "人少", "排队", "氛围", "热闹", "去了", "去过", "刚去", "打算去",
                "准备去", "凑热闹", "观景", "值得去"]),
    ("craft", ["好看", "漂亮", "精美", "精致", "造型", "手工", "制作", "扎", "手艺", "巧",
               "颜色", "配色", "惊艳", "细节", "拍得", "美"]),
    ("culture", ["非遗", "传承", "文化", "历史", "传统", "老祖宗", "小时候", "记忆", "年味",
                 "民俗", "徽州", "瞻淇", "汪满田", "渔梁", "意义", "自豪"]),
    ("emotion", ["希望", "愿", "祝福", "平安", "健康", "发财", "暴富", "顺遂", "开心", "快乐",
                 "想念", "家乡", "回家", "怀念", "祈福", "幸运"]),
]

NEG_WORDS = ["商业化", "变味", "太贵", "贵", "坑", "失望", "差", "丑", "不建议", "别去",
             "人太多", "太挤", "排队", "投诉", "骗", "一般", "不值", "恶心", "无语"]
POS_WORDS = ["好看", "漂亮", "喜欢", "赞", "美", "想去", "支持", "厉害", "震撼", "开心",
             "棒", "爱", "传承", "祝福", "平安", "成功", "精彩", "惊艳", "值得", "自豪"]


def classify_one(text: str) -> tuple[str, str]:
    t = (text or "").strip()
    if not t:
        return "other", "neutral"
    theme = "other"
    for code, words in RULES:
        if any(w in t for w in words):
            theme = code
            break
    neg = sum(1 for w in NEG_WORDS if w in t)
    pos = sum(1 for w in POS_WORDS if w in t)
    if neg > pos:
        sentiment = "negative"
    elif pos > 0:
        sentiment = "positive"
    else:
        sentiment = "neutral"
    return theme, sentiment


def classify(batch: list[dict]) -> list[dict]:
    return [
        {"id": int(x["id"]), "theme": classify_one(x.get("text") or "")[0],
         "sentiment": classify_one(x.get("text") or "")[1]}
        for x in batch
    ]
