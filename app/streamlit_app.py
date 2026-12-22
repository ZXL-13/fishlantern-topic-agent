# -*- coding: utf-8 -*-
"""Streamlit 界面：洞察报告 / 主题分布 / 单条试标 / 质量评估 / 主题体系。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import insights, metrics, mock_llm, report, store  # noqa: E402
from app import llm as llm_mod  # noqa: E402
from app.taxonomy import RUBRIC_NOTE, SENTIMENT_NAMES, SYSTEM_PROMPT, THEME_DEFS, THEME_NAMES, THEMES  # noqa: E402

st.set_page_config(page_title="鱼灯评论主题标注与洞察", page_icon="🐟", layout="wide")

DB_PATH = store.resolve_db()
LABELS_PATH = store.FULL_LABELS if DB_PATH == store.FULL_DB else store.SAMPLE_LABELS
if not LABELS_PATH.exists():
    LABELS_PATH = store.FULL_LABELS if store.FULL_LABELS.exists() else store.SAMPLE_LABELS


@st.cache_data(show_spinner=False)
def load_merged(db_path: str, labels_path: str) -> pd.DataFrame:
    return store.merge_comments_labels(store.load_comments(db_path), store.load_labels(labels_path))


@st.cache_data(show_spinner=False)
def load_eval(labels_path: str) -> dict:
    return metrics.compare(metrics.load_gold(), store.load_labels(labels_path))


@st.cache_data(show_spinner=False)
def load_calls(labels_path: str) -> pd.DataFrame:
    return store.load_calls(labels_path)


if "report" not in st.session_state:
    st.session_state.report = None

merged = load_merged(str(DB_PATH), str(LABELS_PATH))
facts = insights.summarize(merged)
cfg = llm_mod.LLMConfig.from_env()

# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.header("⚙️ 运行信息")
    if cfg.available:
        st.success("已检测到 DEEPSEEK_API_KEY")
    else:
        st.info("未检测到 DEEPSEEK_API_KEY：报告会退回模板，单条试标只能用关键词基线。")
    st.markdown("**当前评论库**")
    st.code(DB_PATH.name)
    st.markdown("**当前标签库**")
    st.code(LABELS_PATH.name)
    st.caption("仓库只带 sample.db + labels_sample.db（每平台 600 条样例）；"
               "全量库/全量标签由 data/build 与 app.labeler 在本地生成，不入库。")
    st.divider()
    st.caption("设计边界：模型只负责给单条评论打主题/情感标签；"
               "统计数字由 pandas 算，报告只允许引用这些数字，另有数字校验兜底。")

st.title("🐟 黄山鱼灯评论 · LLM 主题标注与洞察")
st.caption("评论来自统计建模比赛保留的抖音 / 小红书数据（已脱敏）；"
           "全流程：批量打标（校验 + 缓存续跑）→ 统计聚合 → 洞察报告（数字校验）。")

n_lab = facts.get("n_labeled", 0)
c1, c2, c3, c4 = st.columns(4)
c1.metric("评论文本", facts.get("n_comments", 0))
c2.metric("已标注", n_lab)
c3.metric("覆盖率", f"{facts.get('coverage', 0)}%")
top_theme = facts.get("top_themes", [{}])[0].get("name", "—") if n_lab else "—"
c4.metric("第一主题", top_theme)

tab_report, tab_dist, tab_try, tab_eval, tab_tax = st.tabs(
    ["洞察报告", "主题分布", "单条试标", "质量评估", "主题体系"])

# ---------------- 1. 洞察报告 ----------------
with tab_report:
    st.markdown("#### 报告由模型撰写，但只能引用下面「统计事实」里的数字")
    st.caption("生成后会做数字校验：报告里出现的每个数字都必须能在统计事实里找到，否则标红提示。")
    if not n_lab:
        st.warning("当前没有已标注数据，先运行 `python -m app.labeler`。")
    else:
        col_a, col_b = st.columns([1, 2])
        gen = col_a.button("生成洞察报告", type="primary", width="stretch")
        if gen:
            with st.spinner("正在生成并校验数字…"):
                st.session_state.report = report.generate_report(facts)
        if st.session_state.report is None:
            st.session_state.report = {"markdown": report.template_report(facts),
                                       "source": "template", "error": "尚未点击生成，以下为模板版", "check": None}
        rep = st.session_state.report
        badge = "🤖 模型生成" if rep["source"] == "llm" else "🧩 模板兜底"
        st.markdown(f"**来源：{badge}**" + (f"（原因：{rep['error']}）" if rep["error"] else ""))
        st.markdown(rep["markdown"])
        chk = rep.get("check")
        if chk:
            if chk["ok"]:
                st.success(f"数字校验通过：报告里 {chk['checked']} 个数字都能在统计事实里找到。")
            else:
                st.error(f"发现 {len(chk['unknown'])} 个不在统计事实里的数字：{', '.join(chk['unknown'])}")
        with st.expander("查看统计事实（报告的唯一数字来源）"):
            st.text(insights.facts_to_text(facts))

# ---------------- 2. 主题分布 ----------------
with tab_dist:
    if not n_lab:
        st.info("暂无已标注数据。")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("**各主题评论数（抖音 vs 小红书）**")
            tt = insights.theme_table(merged)
            if not tt.empty:
                st.bar_chart(tt)
            st.caption(RUBRIC_NOTE)
        with right:
            st.markdown("**主题 × 情感**")
            stt = insights.sentiment_table(merged)
            if not stt.empty:
                st.bar_chart(stt)
        st.markdown("**平台 TOP 主题**")
        rows = []
        for name, info in facts.get("by_platform", {}).items():
            for x in info["top_themes"]:
                rows.append({"平台": name, "主题": x["name"], "条数": x["count"], "占比%": x["share"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

        st.markdown("**代表评论（每主题点赞最高 1 条）**")
        reps = facts.get("representatives", {})
        rep_rows = []
        for code in insights.THEME_ORDER:
            for item in reps.get(code, [])[:1]:
                rep_rows.append({"主题": THEME_NAMES[code], "平台": item["platform"],
                                 "点赞": item["like_count"], "评论": item["content"]})
        st.dataframe(pd.DataFrame(rep_rows), hide_index=True, width="stretch")

# ---------------- 3. 单条试标 ----------------
with tab_try:
    st.markdown("**输入一条评论（或点几个示例），看模型与关键词基线分别怎么标**")
    demo = ["请问清明节假期会有活动吗？", "商业化太严重了，门票还贵，不值得专门跑一趟",
            "这是我们村自己的鱼灯，从小看到大，希望一直传下去[爱心]", "[赞][赞][赞]"]
    picked = st.selectbox("示例", ["（自己输入）"] + demo)
    default_text = "" if picked == "（自己输入）" else picked
    text = st.text_area("评论文本", value=default_text, height=90)
    if st.button("标注这条", type="primary"):
        if not text.strip():
            st.warning("先写一条评论。")
        else:
            tc, ts = mock_llm.classify_one(text)
            r1, r2 = st.columns(2)
            with r1:
                st.markdown("**关键词基线**")
                st.write(f"主题：{THEME_NAMES[tc]}（{tc}）")
                st.write(f"情感：{SENTIMENT_NAMES[ts]}（{ts}）")
            with r2:
                st.markdown("**模型（DeepSeek）**")
                client = llm_mod.LLMClient()
                if not client.config.available:
                    st.info("未配置 Key，无法调模型。")
                else:
                    try:
                        recs, _ = client.classify([{"id": 1, "text": text.strip()}])
                        rec = recs[0]
                        st.write(f"主题：{THEME_NAMES[rec['theme']]}（{rec['theme']}）")
                        st.write(f"情感：{SENTIMENT_NAMES[rec['sentiment']]}（{rec['sentiment']}）")
                    except Exception as exc:
                        st.error(f"调用失败：{exc}")
            st.caption("边界：模型输出必须通过校验层（主题/情感必须在体系内），否则重试；"
                       "基线只做关键词命中，正好用来对照模型的价值。")

# ---------------- 4. 质量评估 ----------------
with tab_eval:
    ev = load_eval(str(LABELS_PATH))
    gold_n = ev.get("gold_n", 0)
    if not gold_n:
        st.info("未找到 data/gold.json。")
    else:
        lm = ev["llm"]["metrics"]
        bm = ev["baseline"]["metrics"]
        st.markdown(f"**金标准：{gold_n} 条人工标注**（按平台各抽 30 条，其中 4 条歧义样本单独标注；单标注人，仅用于流程验证）")
        table = pd.DataFrame([
            {"指标": "主题准确率", "模型（LLM）": lm.get("theme_acc"), "关键词基线": bm.get("theme_acc")},
            {"指标": "主题宏平均 F1", "模型（LLM）": lm.get("theme_macro_f1"), "关键词基线": bm.get("theme_macro_f1")},
            {"指标": "情感准确率", "模型（LLM）": lm.get("sentiment_acc"), "关键词基线": bm.get("sentiment_acc")},
            {"指标": "主题+情感同时正确", "模型（LLM）": lm.get("joint_acc"), "关键词基线": bm.get("joint_acc")},
        ])
        st.dataframe(table, hide_index=True, width="stretch")
        cl = ev["llm"]["clean"]
        st.caption(f"剔除 4 条歧义样本后（n={cl.get('n')}）：模型主题准确率 {cl.get('theme_acc')}、"
                   f"情感准确率 {cl.get('sentiment_acc')}、同时正确 {cl.get('joint_acc')}。"
                   "口径：准确率=与单标注人金标准一致的比例，不是“真实准确率”。")

        dis = metrics.disagreement_rows(ev["llm"])
        if not dis.empty:
            st.markdown("**模型与金标准不一致的样例（前 10 条）**")
            st.dataframe(dis[["content", "gold_name", "pred_name", "gold_sentiment", "pred_sentiment"]],
                         hide_index=True, width="stretch")

        calls = load_calls(str(LABELS_PATH))
        if not calls.empty:
            ok_n = int(calls["ok"].sum())
            st.markdown("**调用成本与稳定性**")
            cc = st.columns(4)
            cc[0].metric("请求次数", len(calls))
            cc[1].metric("成功批次", f"{ok_n}/{len(calls)}")
            cc[2].metric("总 tokens", int(calls["prompt_tokens"].sum() + calls["completion_tokens"].sum()))
            cc[3].metric("平均延迟", f"{calls['latency_ms'].mean() / 1000:.2f} s / 批")
            st.caption("批大小 25 条/次；断点续跑：重跑脚本会跳过已标注评论（主键去重）。")
        else:
            st.caption("当前标签库为样例导出版，没有调用日志；调用统计在本地 labels.db 里。")

# ---------------- 5. 主题体系 ----------------
with tab_tax:
    st.markdown("**8 个主主题（单选）+ 3 档情感**")
    st.dataframe(pd.DataFrame(
        [{"code": c, "主题": n, "判定要点": THEME_DEFS[c]} for c, n, _ in THEMES]),
        hide_index=True, width="stretch")
    st.markdown(f"**口径说明：**{RUBRIC_NOTE}")
    st.markdown("**模型系统提示词（Prompt 原文）**")
    st.code(SYSTEM_PROMPT, language="text")
