# -*- coding: utf-8 -*-
"""主题体系（唯一来源）：标注 Prompt、校验层、页面、评测都从这里读。

8 个互斥主主题 + 3 档情感。评论多为短句、口语、带表情符号，
所以额外设 `other` 兜住纯表情、广告、无关内容，避免模型硬凑主题。
"""
from __future__ import annotations

THEMES: list[tuple[str, str, str]] = [
    ("culture", "文化认同与传承", "强调非遗价值、传统传承、文化自豪、地方记忆与历史渊源"),
    ("craft", "造型审美与工艺", "评价鱼灯外观、色彩、造型、制作手艺、匠人技巧、照片好看"),
    ("travel", "旅游体验与打卡", "表达想去/已去现场、现场氛围、拍照机位、食宿交通、排队与游览体验"),
    ("info", "活动信息咨询", "询问或回答时间、地点、场次、门票、预约、路线等事实性信息"),
    ("commerce", "文创消费与购买", "购买鱼灯/文创/周边、价格、链接、店铺、拉群引流等消费相关"),
    ("concern", "商业化争议与建议", "质疑过度商业化、同质化、票价或管理不满、吐槽与改进建议"),
    ("emotion", "个人情感与祝福", "祈福祝愿、思乡怀旧、个人心愿、对家人朋友的祝福"),
    ("other", "无关或无实质内容", "纯表情符号、打招呼、广告、@他人、无法判断或与鱼灯无关"),
]

THEME_CODES = [t[0] for t in THEMES]
THEME_NAMES = {t[0]: t[1] for t in THEMES}
THEME_DEFS = {t[0]: t[2] for t in THEMES}

SENTIMENTS = ["positive", "neutral", "negative"]
SENTIMENT_NAMES = {"positive": "正面", "neutral": "中性", "negative": "负面"}

# 给页面/文档用的一句话口径说明
RUBRIC_NOTE = (
    "主主题单选；短评论优先看“它在干什么”：问时间/地点/门票=info，"
    "说想去/刚去/拍照=travel，问怎么买/多少钱/链接=commerce，"
    "吐槽商业化/票价/人多到体验差=concern，纯表情/广告/无关=other。"
)

SYSTEM_PROMPT = """你是社媒评论主题标注员。对每条鱼灯相关评论，输出主主题（单选）和情感（三选一）。

主题 code：
- culture 文化认同与传承：非遗价值、传统传承、文化自豪、地方记忆、历史渊源
- craft 造型审美与工艺：外观/色彩/造型好看，制作手艺、匠人技巧，照片好看
- travel 旅游体验与打卡：想去/已去、现场氛围、拍照机位、食宿交通、排队游览体验
- info 活动信息咨询：询问或回答时间、地点、场次、门票、预约、路线等事实信息
- commerce 文创消费与购买：买鱼灯/文创/周边、问价格、要链接、问店铺、拉群引流
- concern 商业化争议与建议：质疑过度商业化、同质化、票价或管理不满、吐槽、改进建议
- emotion 个人情感与祝福：祈福祝愿、思乡怀旧、个人心愿、对亲友的祝福
- other 无关或无实质内容：纯表情/标点、打招呼、广告、@他人、与鱼灯无关

情感 code：positive 正面 / neutral 中性（含普通提问、陈述）/ negative 负面（吐槽、失望、反感）。

判定规则：
1. 只能从上面 8 个主题 code 和 3 个情感 code 里选，不得自创新标签。
2. 主主题必须单选。信息咨询即使带情绪也优先 info；明确吐槽体验/收费才归 concern。
3. 吐槽类一律归 concern（负面）：堵车、人多排队久、不推荐、避雷、失望、票价/收费不满、商业化、同质化、管理差、劝别人别去。
   只是陈述现场体验（热闹、氛围好、去过了、拍照好看）不带吐槽的，归 travel。
4. 带 @他人 但后面有实质内容的，按内容归类；只有 @ 或只有表情的归 other。
5. 纯表情、无意义短句、广告、与鱼灯无关的闲话 归 other；普通提问（如“同问”）按被问内容归类，判断不了归 other。
6. 只输出 JSON 对象：{"items":[{"id":整数,"theme":"code","sentiment":"code"}]}，顺序与输入一致，不要解释、不要 Markdown。"""


def build_user_prompt(batch: list[dict]) -> str:
    """batch: [{"id": int, "text": str}] → 拼成给模型的 user 消息。"""
    lines = ["请标注以下评论："]
    for item in batch:
        text = (item.get("text") or "").replace("\n", " ").strip()[:200] or "（空）"
        lines.append(f'{item["id"]}\t{text}')
    lines.append('输出 JSON：{"items":[{"id":1,"theme":"craft","sentiment":"positive"}]}')
    return "\n".join(lines)
