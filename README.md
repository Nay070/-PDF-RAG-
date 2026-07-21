# 书问：中医诊断学本地 RAG 实验室

本项目使用 LangChain、Chroma、DashScope 和 DeepSeek 构建可本地持久化的 PDF RAG。它同时保留原始基线方案与增强方案，通过统一评测集比较检索效果。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

在 `.env` 中填写 `DEEPSEEK_API_KEY` 与 `DASHSCOPE_API_KEY`。上传 PDF 时同时选择 `baseline` 和 `advanced`，然后在界面中问答和运行评测。

## 文档导航

- [架构说明](docs/架构说明.md)
- [使用说明](docs/使用说明.md)
- [评测说明](docs/评测说明.md)

## 命令行评测

```powershell
python evaluation.py --profile baseline
python evaluation.py --profile advanced
python evaluation.py --profile compare
```

评测结果保存在 `eval/`，运行日志保存在 `logs/rag.log`。本系统仅用于教材学习与资料检索，不应用于真实患者诊断或处方。
