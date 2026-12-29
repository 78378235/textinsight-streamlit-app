"""文本分析核心模块。

提供分词、基础统计、词频统计、TextRank 关键词提取、情感分析与可读性评估等纯函数，
不依赖 Streamlit，便于单元测试与复用。
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

import jieba

# ---------------------------------------------------------------------------
# 词典与停用词
# ---------------------------------------------------------------------------

DEFAULT_STOPWORDS = set(
    """
    的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它们 这个 那个
    可以 但是 不是 因为 所以 如果 这样 那样 已经 还是 进行 通过 以及 对于
    关于 同时 其中 之后 之前 目前 表示 认为 需要 能够 应该 一些 一种 以及
    在 有 我 你 他 她 它 们 上 下 中 内 外 为 对 把 被 给 从 到 向 以 于
    也 又 再 很 更 最 太 只 才 就 不 没 无 啊 吧 呢 吗 呀 哦 这 那 其 此
    the a an and or but if then than that this with from by as is are was were
    be been being of to in on at for it its we you they he she his her our their
    have has had do does did not no so such very more most can will just also
    """.split()
)

POSITIVE_LEXICON = {
    "好": 1.0, "优秀": 2.0, "棒": 1.8, "喜欢": 1.6, "满意": 1.6, "方便": 1.3,
    "高效": 1.6, "快速": 1.2, "清晰": 1.2, "稳定": 1.4, "准确": 1.4, "推荐": 1.6,
    "精彩": 1.8, "成功": 1.5, "提升": 1.3, "改善": 1.3, "增长": 1.3, "创新": 1.4,
    "可靠": 1.4, "友好": 1.3, "美观": 1.3, "惊喜": 1.7, "值得": 1.4, "顺利": 1.4,
    "乐观": 1.4, "积极": 1.4, "突破": 1.6, "领先": 1.6, "完善": 1.2, "强大": 1.4,
    "good": 1.0, "great": 1.8, "excellent": 2.0, "best": 2.0, "happy": 1.5,
    "like": 1.2, "love": 1.8, "useful": 1.3, "fast": 1.1, "easy": 1.2,
    "success": 1.6, "improve": 1.3, "recommend": 1.5, "amazing": 1.8,
}

NEGATIVE_LEXICON = {
    "差": -1.2, "糟糕": -2.0, "糟糕的": -2.0, "烂": -2.0, "讨厌": -1.8,
    "失望": -1.8, "问题是": -1.0, "问题": -1.2, "错误": -1.5, "失败": -1.8,
    "卡顿": -1.5, "缓慢": -1.3, "复杂": -1.1, "难用": -1.7, "不方便": -1.5,
    "崩溃": -2.0, "延迟": -1.2, "缺陷": -1.5, "不足": -1.2, "下降": -1.2,
    "风险": -1.3, "担忧": -1.5, "焦虑": -1.6, "愤怒": -1.8, "浪费": -1.6,
    "麻烦": -1.3, "昂贵": -1.2, "差评": -2.0, "无法": -1.0, "不能": -0.8,
    "bad": -1.2, "worst": -2.0, "terrible": -2.0, "slow": -1.2, "bug": -1.4,
    "fail": -1.6, "error": -1.4, "hate": -1.8, "disappoint": -1.7,
    "expensive": -1.2, "difficult": -1.1, "problem": -1.2,
}

NEGATIONS = {"不", "没", "没有", "无", "并非", "未", "别", "not", "never", "no", "hardly"}
INTENSIFIERS = {"很": 1.4, "非常": 1.6, "特别": 1.6, "极其": 1.8, "十分": 1.5,
                "太": 1.4, "更": 1.3, "最": 1.7, "稍微": 0.7, "有点": 0.8,
                "very": 1.5, "extremely": 1.8, "really": 1.4, "quite": 1.2}

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
EN_RE = re.compile(r"[A-Za-z]+")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
SENT_SPLIT_RE = re.compile(r"[。！？!?；;]+|\n+")
PUNCT_RE = re.compile(r"[，,。．.！？!?；;：:'\"、（）()\[\]{}《》<>“”‘’—\-…·]")


# ---------------------------------------------------------------------------
# 分词与统计
# ---------------------------------------------------------------------------

def tokenize(text: str, remove_stopwords: bool = False,
             custom_stopwords: Iterable[str] | None = None) -> List[str]:
    """中文使用 jieba 精确模式，英文按单词切分，统一小写并过滤标点与单字。"""
    if not text or not text.strip():
        return []
    stops = set(DEFAULT_STOPWORDS)
    if custom_stopwords:
        stops.update(w.strip().lower() for w in custom_stopwords if w.strip())

    tokens: List[str] = []
    for seg in jieba.cut(text, cut_all=False):
        seg = seg.strip().lower()
        if not seg:
            continue
        # 保留中文词（>=2 字）与英文词（>=2 字符）；数字不参与词频
        if CJK_RE.fullmatch(seg) and len(seg) >= 2:
            tokens.append(seg)
        elif EN_RE.fullmatch(seg) and len(seg) >= 2:
            tokens.append(seg)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in stops]
    return tokens


def compute_basic_stats(text: str) -> Dict[str, float]:
    """计算文本基础指标。"""
    text = text or ""
    stripped = text.strip()
    sentences = [s.strip() for s in SENT_SPLIT_RE.split(stripped) if s.strip()]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", stripped) if p.strip()]
    cjk_chars = sum(len(m.group()) for m in CJK_RE.finditer(text))
    en_words = EN_RE.findall(text)
    numbers = NUM_RE.findall(text)
    punctuation = PUNCT_RE.findall(text)
    total_chars = len(text)
    non_space_chars = len(re.sub(r"\s", "", text))
    tokens = tokenize(text, remove_stopwords=True)
    unique_tokens = set(tokens)

    return {
        "总字符数": total_chars,
        "非空白字符数": non_space_chars,
        "中文字符数": cjk_chars,
        "英文单词数": len(en_words),
        "数字个数": len(numbers),
        "标点数量": len(punctuation),
        "句子数": len(sentences),
        "段落数": len(paragraphs),
        "有效词数": len(tokens),
        "不重复词数": len(unique_tokens),
        "词汇丰富度(TTR)": round(len(unique_tokens) / len(tokens), 4) if tokens else 0.0,
        "平均句长(字)": round(non_space_chars / len(sentences), 1) if sentences else 0.0,
        "标点密度(%)": round(len(punctuation) / non_space_chars * 100, 2) if non_space_chars else 0.0,
        "预计阅读时长(分)": round(max(non_space_chars / 400, 0.1), 1) if non_space_chars else 0.0,
    }


def word_frequency(tokens: Iterable[str], top_n: int = 20) -> List[Tuple[str, int]]:
    """返回出现频次最高的前 top_n 个词。"""
    return Counter(tokens).most_common(top_n)


def textrank_keywords(tokens: List[str], top_n: int = 10,
                      window: int = 5, damping: float = 0.85,
                      iterations: int = 20) -> List[Tuple[str, float]]:
    """基于共现窗口的简易 TextRank 关键词提取（纯 Python 实现）。"""
    if not tokens:
        return []
    vocab = sorted(set(tokens))
    idx = {w: i for i, w in enumerate(vocab)}
    n = len(vocab)
    graph: List[defaultdict[int, float]] = [defaultdict(float) for _ in range(n)]

    for i, tok in enumerate(tokens):
        for j in range(i + 1, min(i + window, len(tokens))):
            a, b = idx[tok], idx[tokens[j]]
            if a == b:
                continue
            graph[a][b] += 1.0
            graph[b][a] += 1.0

    scores = [1.0] * n
    for _ in range(iterations):
        new_scores = [1.0 - damping] * n
        for i in range(n):
            neighbors = graph[i]
            total = sum(neighbors.values())
            if total == 0:
                continue
            for j, weight in neighbors.items():
                new_scores[i] += damping * (weight / total) * scores[j]
        scores = new_scores

    ranked = sorted(zip(vocab, scores), key=lambda x: x[1], reverse=True)
    return [(w, round(s, 4)) for w, s in ranked[:top_n]]


# ---------------------------------------------------------------------------
# 情感分析（轻量规则词典，无需外部模型，云端启动快）
# ---------------------------------------------------------------------------

def sentiment_analysis(text: str) -> Dict[str, object]:
    """基于情感词典 + 否定词 + 程度副词的规则情感打分。"""
    if not text or not text.strip():
        return {"score": 0.0, "label": "中性", "positive": 0.0, "negative": 0.0,
                "hits": [], "positive_terms": [], "negative_terms": []}

    # 逐句扫描，避免跨句否定误判
    positive_hits: List[str] = []
    negative_hits: List[str] = []
    details: List[Dict[str, object]] = []
    total = 0.0

    for sentence in SENT_SPLIT_RE.split(text):
        if not sentence.strip():
            continue
        for word, base in {**POSITIVE_LEXICON, **NEGATIVE_LEXICON}.items():
            for m in re.finditer(re.escape(word), sentence, flags=re.IGNORECASE):
                start = m.start()
                prefix = sentence[max(0, start - 4):start]
                weight = base
                for intensifier, factor in INTENSIFIERS.items():
                    if intensifier in prefix:
                        weight *= factor
                        break
                if any(neg in prefix for neg in NEGATIONS):
                    weight = -weight * 0.8
                total += weight
                if weight > 0:
                    positive_hits.append(word)
                elif weight < 0:
                    negative_hits.append(word)
                details.append({"词语": word, "分值": round(weight, 2), "情感": "正向" if weight > 0 else "负向"})

    # 归一化到 [-1, 1]，使用 tanh 压缩长文本极值
    normalized = math.tanh(total / 5.0) if total else 0.0
    if normalized >= 0.15:
        label = "积极"
    elif normalized <= -0.15:
        label = "消极"
    else:
        label = "中性"

    return {
        "score": round(normalized, 3),
        "label": label,
        "positive": round(sum(POSITIVE_LEXICON.get(w, 0) for w in positive_hits), 2),
        "negative": round(sum(NEGATIVE_LEXICON.get(w, 0) for w in negative_hits), 2),
        "hits": details,
        "positive_terms": Counter(positive_hits).most_common(8),
        "negative_terms": Counter(negative_hits).most_common(8),
    }


def readability_assessment(stats: Dict[str, float], text: str) -> Dict[str, str]:
    """根据平均句长、词汇丰富度与标点密度给出易读性建议。"""
    avg_len = stats.get("平均句长(字)", 0.0)
    ttr = stats.get("词汇丰富度(TTR)", 0.0)
    punct = stats.get("标点密度(%)", 0.0)

    if avg_len == 0:
        return {"易读性等级": "无法评估", "建议": "请先输入文本。"}
    if avg_len <= 25 and ttr >= 0.45:
        level = "轻松易读"
        advice = "句式短、用词丰富，适合大众阅读与新媒体传播。"
    elif avg_len <= 40:
        level = "中等难度"
        advice = "句子长度适中；可适当拆分长句并替换生僻词以提升流畅度。"
    else:
        level = "偏难阅读"
        advice = "长句较多，建议拆分并列结构、增加标点停顿（当前标点密度 %.1f%%）。" % punct

    if ttr < 0.3 and stats.get("有效词数", 0) >= 20:
        advice += " 词汇重复度偏高，可补充同义表达。"

    return {"易读性等级": level, "建议": advice}
