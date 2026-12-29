# 文本洞察 · TextInsight Studio

一个基于 **Streamlit** 的中文 / 英文文本分析 Web 应用，集成了网络爬虫、数据清洗、ECharts 可视化与情感分析，支持实时统计、词频分析、TextRank 关键词提取、情感倾向判断、可读性评估与结果导出。全部计算在本地/云端内存中完成，无需外部模型或 API Key。

## 功能特性

- **多方式输入**：手动粘贴、内置示例文本、上传 `.txt` / `.md` / `.csv` 文件、通过 `requests + BeautifulSoup` 抓取公开网页正文
- **数据清洗**：移除脚本/样式/导航等噪声标签，提取 `article`/`main` 语义正文，统一空白与编码
- **基础统计**：字符数、中英文词数、句子/段落数、标点密度、词汇丰富度（TTR）、平均句长、预计阅读时长
- **词频与关键词**：jieba 分词 + 停用词过滤（支持自定义）、ECharts 交互式高频词条形图、TextRank 关键词、词云（自动检测中文字体）
- **情感分析**：情感词典结合程度副词与否定词规则，输出情感分值、倾向标签、ECharts 仪表盘与命中明细
- **可读性评估与导出**：易读性等级及修改建议，支持下载 JSON 完整报告与 CSV 词频表

## 项目结构

```
.
├── app.py                    # Streamlit 主入口（界面与交互）
├── analysis.py               # 核心分析函数（纯 Python）
├── crawler.py                # 网络爬虫与 HTML 正文清洗模块
├── sample_texts.py           # 内置示例文本
├── assets/echarts.min.js     # 本地打包的 ECharts 5.5.1 前端库
├── requirements.txt          # 依赖声明
├── .streamlit/config.toml    # 页面主题配置
└── tests/test_analysis.py    # 单元测试
```

## 本地运行

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

运行单元测试：

```bash
python -m unittest discover -s tests -v
```

## 部署到 Streamlit Community Cloud

1. 将本仓库推送到 **GitHub** 并设为 Public（Streamlit Community Cloud 仅支持 GitHub 仓库）。
2. 访问 [share.streamlit.io](https://share.streamlit.io)，使用 GitHub 账号登录并授权访问仓库。
3. 点击 **New app → From existing repo**，选择仓库、分支（`main`）与主文件（`app.py`）。
4. 点击 **Deploy**，等待依赖安装完成，即可获得形如 `https://<app-name>.streamlit.app` 的公开访问链接。
5. 后续向 `main` 分支 `git push` 会自动触发云端重新部署。

## 依赖说明

`requirements.txt` 已包含全部运行依赖并限定兼容版本；应用不读取任何密钥，也不持久化用户文本，可直接公开部署。
