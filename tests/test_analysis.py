"""核心分析模块单元测试：python -m unittest discover -s tests -v"""

import unittest

from analysis import (
    compute_basic_stats,
    sentiment_analysis,
    textrank_keywords,
    tokenize,
    word_frequency,
)
from crawler import clean_html, fetch_web_text


class TestAnalysis(unittest.TestCase):
    def test_tokenize(self):
        tokens = tokenize("人工智能技术非常高效，Python 很好用。", remove_stopwords=True)
        self.assertIn("人工智能", tokens)
        self.assertIn("python", tokens)

    def test_stats(self):
        stats = compute_basic_stats("今天天气很好。我们一起去公园。")
        self.assertEqual(stats["句子数"], 2)
        self.assertEqual(stats["中文字符数"], 13)  # 今天天气很好我们一起去公园
        self.assertGreater(stats["中文字符数"], 0)
        self.assertEqual(stats["英文单词数"], 0)

    def test_frequency(self):
        freq = word_frequency(["技术", "技术", "应用"], top_n=2)
        self.assertEqual(freq[0], ("技术", 2))

    def test_textrank(self):
        tokens = ["数据", "分析", "数据", "分析", "系统", "数据", "分析"]
        kw = textrank_keywords(tokens, top_n=3)
        self.assertEqual(len(kw), 3)
        self.assertIn(kw[0][0], {"数据", "分析"})

    def test_sentiment(self):
        pos = sentiment_analysis("这个工具非常好用，稳定又高效，值得推荐。")
        neg = sentiment_analysis("系统经常卡顿，导出失败，非常令人失望。")
        self.assertEqual(pos["label"], "积极")
        self.assertEqual(neg["label"], "消极")
        self.assertGreater(pos["score"], neg["score"])

    def test_clean_html(self):
        raw = "<html><script>alert(1)</script><body><article><h1>标题</h1><p>正文内容。</p></article><nav>导航</nav></body></html>"
        cleaned = clean_html(raw)
        self.assertIn("标题", cleaned)
        self.assertIn("正文内容", cleaned)
        self.assertNotIn("alert", cleaned)
        self.assertNotIn("导航", cleaned)

    def test_fetch_web_text_invalid_url(self):
        with self.assertRaises(ValueError):
            fetch_web_text("ftp://example.com/a")


if __name__ == "__main__":
    unittest.main()
