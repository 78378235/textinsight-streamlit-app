"""文本洞察 · TextInsight Studio —— 基于 Streamlit 的中文文本分析 Web 应用。

功能：文本输入/上传、基础统计、词频分析、TextRank 关键词、情感分析、可读性评估与报告导出。
本地运行：streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests
import streamlit as st

from analysis import (
    compute_basic_stats,
    readability_assessment,
    sentiment_analysis,
    textrank_keywords,
    tokenize,
    word_frequency,
)
from crawler import fetch_web_text
from sample_texts import SAMPLES

st.set_page_config(
    page_title="文本洞察 · TextInsight Studio",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 样式
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main .block-container { padding-top: 2rem; max-width: 1180px; }
    .title-block { border-left: 4px solid #1f2937; padding-left: 16px; margin-bottom: 1.5rem; }
    .title-block h1 { font-size: 2rem; margin-bottom: 0.25rem; }
    .caption { color: #6b7280; font-size: 0.95rem; }
    .stMetric { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; }
    div[data-testid="stTabs"] button { font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# 侧边栏：输入与参数
# ---------------------------------------------------------------------------
def _find_cjk_font() -> str | None:
    """查找可用的中文字体文件，用于词云渲染；找不到则返回 None。"""
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _echarts_html(option: dict, height: int = 400) -> str:
    """将 ECharts 配置渲染为内嵌 HTML 组件（本地打包 JS，云端无需外部 CDN）。"""
    js_path = Path(__file__).resolve().parent / "assets" / "echarts.min.js"
    js_code = js_path.read_text(encoding="utf-8") if js_path.exists() else ""
    opt_json = json.dumps(option, ensure_ascii=False)
    return f"""
    <div id="echart_{abs(hash(opt_json))}" style="width:100%;height:{height}px;"></div>
    <script>{js_code}</script>
    <script>
      (function () {{
        var el = document.getElementById('echart_{abs(hash(opt_json))}');
        var chart = echarts.init(el);
        chart.setOption({opt_json});
        window.addEventListener('resize', function () {{ chart.resize(); }});
      }})();
    </script>
    """


@st.cache_data(show_spinner="正在抓取并清洗网页正文……", ttl=600)
def _fetch_url_cached(url: str) -> str:
    return fetch_web_text(url)


def read_uploaded_file(uploaded) -> str:
    """读取 txt / md / csv 文件并提取文本内容。"""
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".csv"):
        for enc in ("utf-8-sig", "gb18030", "utf-8"):
            try:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc)
                cols = [c for c in df.columns if isinstance(c, str)]
                return "\n".join(
                    " ".join(str(v) for v in row if pd.notna(v))
                    for row in df[cols].values
                )
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue
        return ""
    for enc in ("utf-8-sig", "gb18030", "utf-8"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return ""


with st.sidebar:
    st.header("输入与设置")
    st.caption("粘贴文本、抓取网页、上传文件或选用示例")

    source = st.radio("文本来源", ["手动输入", "示例文本", "上传文件", "网页抓取"], horizontal=False)

    text = ""
    if source == "示例文本":
        sample_name = st.selectbox("选择示例", list(SAMPLES.keys()))
        text = SAMPLES[sample_name]
    elif source == "上传文件":
        uploaded = st.file_uploader("支持 .txt / .md / .csv", type=["txt", "md", "csv"])
        if uploaded is not None:
            text = read_uploaded_file(uploaded)
            if not text:
                st.error("文件解码失败，请尝试 UTF-8 编码的文本文件。")
    elif source == "网页抓取":
        url_input = st.text_input("公开网页 URL", placeholder="https://example.com/article")
        if url_input.strip():
            try:
                text = _fetch_url_cached(url_input.strip())
                st.caption(f"已抓取并清洗正文 {len(text)} 字符")
            except (ValueError, requests.RequestException) as exc:
                st.error(f"抓取失败：{exc}")
    else:
        text = st.text_area(
            "待分析文本",
            height=320,
            placeholder="在此粘贴需要分析的中文或英文文本……",
        )

    st.divider()
    top_n = st.slider("高频词显示数量", 5, 30, 15)
    remove_stop = st.checkbox("过滤停用词", value=True)
    custom_stop = st.text_input("自定义停用词（空格分隔）", placeholder="例如：公司 产品")
    st.caption("分析完全在云端实时完成，不保存您的文本内容。")

# ---------------------------------------------------------------------------
# 主区域
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="title-block"><h1>文本洞察 · TextInsight Studio</h1>'
    '<div class="caption">中文 / 英文文本统计分析 · 词频与关键词 · 情感倾向 · 可读性评估</div></div>',
    unsafe_allow_html=True,
)

if not text or not text.strip():
    st.info("请在左侧选择「示例文本」快速体验，或粘贴 / 上传一段文本开始分析。")
    st.stop()

custom_list = [w for w in custom_stop.split() if w.strip()]
tokens = tokenize(text, remove_stopwords=remove_stop, custom_stopwords=custom_list)
stats = compute_basic_stats(text)
freq = word_frequency(tokens, top_n=top_n)
keywords = textrank_keywords(tokens, top_n=10)
sentiment = sentiment_analysis(text)
readability = readability_assessment(stats, text)

tab_overview, tab_words, tab_sentiment, tab_report = st.tabs(
    ["概览统计", "词频与关键词", "情感分析", "可读性与报告"]
)

# ---- Tab 1: 概览 ----
with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("总字符数", stats["总字符数"])
    c2.metric("中文字符数", stats["中文字符数"])
    c3.metric("句子数", stats["句子数"])
    c4.metric("有效词数", stats["有效词数"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("英文单词数", stats["英文单词数"])
    c6.metric("不重复词数", stats["不重复词数"])
    c7.metric("词汇丰富度 TTR", f"{stats['词汇丰富度(TTR)']:.3f}")
    c8.metric("平均句长(字)", stats["平均句长(字)"])

    st.subheader("文本结构指标")
    detail_df = pd.DataFrame(
        [{"指标": k, "数值": v} for k, v in stats.items()]
    )
    st.dataframe(detail_df, use_container_width=True, hide_index=True)

    st.subheader("文本预览")
    preview = text if len(text) <= 600 else text[:600] + "……"
    st.write(preview)

# ---- Tab 2: 词频与关键词 ----
with tab_words:
    if not freq:
        st.warning("未提取到有效词汇，请检查文本或关闭停用词过滤。")
    else:
        freq_df = pd.DataFrame(freq, columns=["词语", "频次"])
        left, right = st.columns([3, 2])
        with left:
            st.subheader(f"Top {len(freq)} 高频词（ECharts 交互图表）")
            words = [w for w, _ in reversed(freq)]
            counts = [c for _, c in reversed(freq)]
            echarts_option = {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": 90, "right": 30, "top": 20, "bottom": 30},
                "xAxis": {"type": "value", "name": "频次"},
                "yAxis": {"type": "category", "data": words},
                "series": [{
                    "type": "bar",
                    "data": counts,
                    "itemStyle": {"color": "#1f2937", "borderRadius": [0, 4, 4, 0]},
                    "label": {"show": True, "position": "right"},
                }],
            }
            st.components.v1.html(_echarts_html(echarts_option, 420), height=430)
        with right:
            st.subheader("词频明细")
            st.dataframe(freq_df, use_container_width=True, hide_index=True, height=420)

        st.subheader("TextRank 关键词")
        kw_df = pd.DataFrame(keywords, columns=["关键词", "权重"])
        st.dataframe(kw_df, use_container_width=True, hide_index=True)

        # 词云（仅在服务器存在中文字体时展示，避免中文乱码）
        font_path = _find_cjk_font()
        if font_path:
            try:
                from wordcloud import WordCloud

                wc = WordCloud(
                    font_path=font_path,
                    width=900,
                    height=380,
                    background_color="white",
                    max_words=80,
                    colormap="Greys",
                ).generate(" ".join(tokens))
                st.subheader("词云")
                st.image(wc.to_array(), use_container_width=True)
            except Exception as exc:  # pragma: no cover
                st.caption(f"词云生成跳过：{exc}")

# ---- Tab 3: 情感分析 ----
with tab_sentiment:
    score = float(sentiment["score"])
    label = str(sentiment["label"])
    st.subheader("情感倾向")
    c1, c2, c3 = st.columns(3)
    c1.metric("情感判定", label)
    c2.metric("情感分值", f"{score:+.3f}")
    c3.metric("命中情感词", len(sentiment["hits"]))

    st.progress((score + 1) / 2, text=f"消极 ← 中性 → 积极（当前：{label}）")
    st.caption("分值范围 -1.0 ~ +1.0，基于情感词典、程度副词与否定词规则计算。")
    gauge_option = {
        "series": [{
            "type": "gauge",
            "min": -1, "max": 1, "startAngle": 200, "endAngle": -20,
            "progress": {"show": True, "width": 18, "itemStyle": {"color": "#1f2937"}},
            "axisLine": {"lineStyle": {"width": 18, "color": [[1, "#e5e7eb"]]}},
            "axisTick": {"show": False}, "splitLine": {"show": False}, "axisLabel": {"show": False},
            "pointer": {"itemStyle": {"color": "#1f2937"}},
            "detail": {"valueAnimation": True, "formatter": "{value}", "fontSize": 28},
            "data": [{"value": score, "name": label}],
        }],
    }
    st.components.v1.html(_echarts_html(gauge_option, 280), height=290)

    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown("**正向情感词**")
        pos_terms = sentiment["positive_terms"]
        st.dataframe(
            pd.DataFrame(pos_terms, columns=["词语", "次数"]) if pos_terms else pd.DataFrame(columns=["词语", "次数"]),
            use_container_width=True, hide_index=True,
        )
    with col_neg:
        st.markdown("**负向情感词**")
        neg_terms = sentiment["negative_terms"]
        st.dataframe(
            pd.DataFrame(neg_terms, columns=["词语", "次数"]) if neg_terms else pd.DataFrame(columns=["词语", "次数"]),
            use_container_width=True, hide_index=True,
        )

    if sentiment["hits"]:
        st.subheader("命中明细")
        st.dataframe(pd.DataFrame(sentiment["hits"]), use_container_width=True, hide_index=True)

# ---- Tab 4: 可读性与报告 ----
with tab_report:
    st.subheader("可读性评估")
    st.metric("易读性等级", readability["易读性等级"])
    st.write(readability["建议"])

    st.subheader("导出分析结果")
    report = {
        "基础统计": stats,
        "高频词": freq,
        "TextRank关键词": keywords,
        "情感分析": {k: v for k, v in sentiment.items() if k != "hits"},
        "可读性": readability,
    }
    json_bytes = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
    csv_bytes = freq_df.to_csv(index=False).encode("utf-8-sig")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button("下载完整报告 (JSON)", json_bytes, "text_analysis_report.json", "application/json")
    with d2:
        st.download_button("下载词频表 (CSV)", csv_bytes, "word_frequency.csv", "text/csv")

    st.subheader("运行信息")
    st.caption("Streamlit Community Cloud · 纯 Python 实现 · 无需外部模型或 API Key")
