# Dify 文档问答助手（Dify RAG Assistant）

一个基于 RAG（检索增强生成）的 **Dify 中文文档智能问答系统**。
喂入 Dify 官方文档，就能用自然语言提问，系统精准检索原文并作答，**每个回答都标注来源链接**，避免"瞎编"。

## 它能做什么

- 输入：Dify 官方中文文档（312 个 .mdx 文件）
- 提问：如"怎么创建知识库""怎么部署"
- 输出：基于文档原文的准确回答 + **来源出处**（可点击跳转到原文）

## 效果演示

![rag.png](rag.png)

## 技术栈

| 环节 | 技术 |
|------|------|
| 文档解析 | python + 正则清洗（frontmatter / JSX 标签 / Markdown 符号） |
| 切块 | 递归切块（按句号切分，保证语义完整） |
| 向量化 | BGE-M3（中英双语 embedding 模型） |
| 向量存储 | ChromaDB（持久化落盘） |
| 生成 | DeepSeek API |
| 防幻觉 | prompt 约束 + 出处追踪 |

## 快速开始

1. 克隆仓库
2. 安装依赖：`pip install chromadb sentence-transformers requests`
3. 配置 key：设置环境变量 `DEEPSEEK_API_KEY=sk-xxx`（或在项目目录放 `.deepseek_key` 文件）
4. 下载数据：`git clone --depth 1 https://github.com/langgenius/dify-docs.git`
5. 建库：`python build_dify_index.py`
6. 提问：`python ask_dify.py "怎么创建知识库"`


## 质量评估（Ragas）

用 [Ragas](https://docs.ragas.io/) 对 6 个真实问题做忠实度（Faithfulness）评估，
DeepSeek 作为裁判模型。

| 阶段 | top_k | Faithfulness |
|------|-------|--------------|
| 初版 | 3 | 0.72 |
| 优化后 | 9 | **0.98** |

**诊断与优化**：初版 top_k=3 召回不足，正确答案散落在第 2~10 名导致漏答；
通过 `diagnose.py` 检查检索命中分布，把 top_k 提到 9 补足召回，忠实度提升 0.26。

评估复现：`python eval_dify_ragas.py`



## 核心亮点

1. **出处追踪**：每个回答标注来源链接，可解释、可追溯
2. **防幻觉**：prompt 约束"资料没有就说不知道"，实测不会瞎编
3. **递归切块**：按句号切分，避免切断语义，检索更精准
4. **全链路手写**：从文档解析到向量检索到生成，每一步都是自己实现，不依赖现成框架

## 项目结构

Dify_rag/
├── parse_mdx.py # 文档清洗（去 frontmatter / JSX / Markdown）
├── build_dify_index.py # 批量建库（遍历 312 文件 → 切块 → 向量化 → 入库）
├── ask_dify.py # 问答入口（检索 + 生成 + 出处）
├── hello_deepseek.py # DeepSeek API 封装
├── config.py # 路径与配置
└── demo.png # 效果截图
