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
| 优化后 | 9 | **0.88~0.98** |

**诊断与优化**：初版 top_k=3 召回不足，正确答案散落在第 2~10 名导致漏答；
通过 `diagnose.py` 检查检索命中分布，把 top_k 提到 9 补足召回，忠实度从 0.72 提升到 0.88+。
（注：Faithfulness 由 DeepSeek 裁判模型打分，同一批问题每次运行有 0.0x~0.1 的抖动，属正常。）

评估复现：`python eval_dify_ragas.py`

### Rerank 实验（结论：本场景不适用）

曾尝试在召回后用 BGE-Reranker 精排、只喂前 3 块，实测结果：

| 方案 | 喂入块数 | Faithfulness |
|------|---------|--------------|
| 纯向量 top_k=9 | 9 | 0.88 |
| 召回9 + rerank 取3 | 3 | 0.81 |

**结论**：Faithfulness 不升反降。原因是 Dify 文档同一主题存在多个版本页面
（cloud / self-host 等），正确答案天然**分散在多个文档块**中；rerank 精排虽然
把最相关的块排到前面，但裁掉其余块会导致「答不全」，忠实度反而下降。

### 父文档检索实验（结论：回答更连贯，分数略降 0.03）

尝试「小块检索、大块回答」的父文档检索（Parent Document Retriever）：

| 方案 | top_k | Faithfulness |
|------|-------|--------------|
| 单层小块（120 字） | 9 | 0.88 |
| 父文档检索（500 字父块） | 9 | 0.85 |
| 父文档检索 | 6 | 0.71 |

**结论**：
1. 父文档检索能完整读出跨块的上下文（如"创建知识库"的「方式一 + 方式二」），
   回答更连贯，但会拉进无关父块，Faithfulness 略降 0.03。
2. **top_k 是甜点区，不能降**：降到 6 直接漏答（0.71）。本场景答案天然分散靠后，
   top_k=9 是稳定甜点。

**最终方案**：`ask_dify.py` 用 `--parent` 开关支持两种模式——默认单层小块（稳定 0.88），
`--parent` 切换父文档检索（回答更连贯）。

**判断**：Rerank 适合「答案集中在 1~2 块」的场景；本项目「答案跨文档分散」的场景下，
保持 top_k=9 的召回方案更优，故不纳入正式方案。



## 核心亮点

1. **出处追踪**：每个回答标注来源链接，可解释、可追溯
2. **防幻觉**：prompt 约束"资料没有就说不知道"，实测不会瞎编
3. **递归切块**：按句号切分，避免切断语义，检索更精准
4. **全链路手写**：从文档解析到向量检索到生成，每一步都是自己实现，不依赖现成框架
5. **实验驱动调优**：用 Ragas 量化评估，通过诊断定位召回不足并优化；对 Rerank 做 A/B 实验，得出"本场景不适用"的结论

## 项目结构

Dify_rag/
├── parse_mdx.py # 文档清洗（去 frontmatter / JSX / Markdown）
├── build_dify_index.py # 批量建库（遍历 312 文件 → 切块 → 向量化 → 入库）
├── ask_dify.py # 问答入口（检索 + 生成 + 出处）
├── diagnose.py # 检索诊断（查命中分布）
├── eval_dify_ragas.py # Ragas 忠实度评估
├── hello_deepseek.py # DeepSeek API 封装
├── config.py # 路径与配置
└── rag.png # 效果截图
