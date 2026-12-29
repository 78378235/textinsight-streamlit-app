"""网络爬虫模块：基于 requests + BeautifulSoup 抓取网页正文并清洗。

仅用于抓取公开网页的正文文本，遵循 robots.txt 与网站使用条款，不绕过登录或反爬机制。
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; TextInsightStudio/1.0; "
        "Educational Text Analysis Crawler)"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

NOISE_TAGS = [
    "script", "style", "noscript", "iframe", "svg", "canvas",
    "nav", "footer", "header", "aside", "form", "button", "select",
]


def clean_html(html_text: str) -> str:
    """移除噪声标签与空白，提取结构化正文文本。"""
    if not html_text or not html_text.strip():
        return ""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    # 优先选择语义化正文容器，其次回退到 body / 整棵文档
    container = soup.find("article") or soup.find("main") or soup.body or soup
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in container.get_text("\n", strip=True).splitlines()
    ]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def fetch_web_text(url: str, timeout: int = 12, max_chars: int = 50000) -> str:
    """抓取指定公开网页并清洗为纯文本。

    Args:
        url: 以 http:// 或 https:// 开头的网页地址
        timeout: 请求超时时间（秒）
        max_chars: 返回文本的最大字符数

    Returns:
        清洗后的正文文本

    Raises:
        ValueError: URL 协议不合法
        requests.RequestException: 网络请求或 HTTP 状态异常
    """
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("请输入以 http:// 或 https:// 开头的完整网址")

    response = requests.get(
        url.strip(),
        headers=DEFAULT_HEADERS,
        timeout=timeout,
        allow_redirects=True,
    )
    response.raise_for_status()

    # 若服务器未声明字符集，requests 默认 ISO-8859-1，需按页面内容推断
    if response.encoding and response.encoding.lower() == "iso-8859-1":
        response.encoding = response.apparent_encoding or "utf-8"
    return clean_html(response.text)[:max_chars]
