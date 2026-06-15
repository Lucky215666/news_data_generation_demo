# News Data Generation Demo

基于 LLM 的新闻数据结构化生成工具，将原始新闻文本转换为可用于模型训练的格式。

## 功能

- **原始新闻生成**：`make_raw_news.py` 生成模拟新闻数据（CSV 格式）
- **结构化数据生成**：`generate.py` 调用 LLM 将新闻文本转换为结构化训练数据
  - 生成摘要（80-120字）
  - 生成 2 个问答对
  - 生成 1-3 个标签
- **自动质检**：验证输出格式和内容完整性
- **Excel 报告**：生成质量分析报告

## 环境要求

- Python 3.8+
- pandas
- openai
- tqdm
- python-dotenv
- openpyxl

## 安装依赖

```bash
pip install -r requirements.txt
```

或手动安装：

```bash
pip install pandas openai tqdm python-dotenv openpyxl
```

## 配置

在项目根目录创建 `.env` 文件：

```env
MOCK_MODE=0
MODEL_NAME=qwen-plus
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_API_KEY=你的API_KEY
```

- `MOCK_MODE=1`：模拟模式，不调用真实 API
- `MOCK_MODE=0`：使用真实 API

## 使用

**1. 生成原始新闻数据**

```bash
python make_raw_news.py
```

**2. 运行数据生成管道**

```bash
python generate.py
```

**3. 输出文件**

| 文件 | 说明 |
|------|------|
| `raw_news.csv` | 原始新闻数据 |
| `generated_news.jsonl` | 成功生成的结构化数据 |
| `failed_news.jsonl` | 生成失败的数据 |
| `quality_report.xlsx` | 质量分析报告 |

## 输出格式

生成的结构化数据格式（JSONL）：

```json
{
  "id": "news_001",
  "title": "多所高校启动人工智能通识课程建设",
  "category": "教育",
  "summary": "...",
  "qa_pairs": [
    {"question": "...", "answer": "..."},
    {"question": "...", "answer": "..."}
  ],
  "tags": ["教育", "AI", "高校"],
  "model": "qwen-plus",
  "prompt_version": "v1",
  "elapsed_seconds": 1.234,
  "usage": {}
}
```

## 项目结构

```
news_data_generation_demo/
├── .env              # API 配置（不上传）
├── .gitignore
├── README.md
├── make_raw_news.py  # 生成原始新闻
├── generate.py       # LLM 生成管道
└── raw_news.csv      # 原始数据
```