import os

import json
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_openai import ChatOpenAI
from ragas.llms import LangchainLLMWrapper
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import Faithfulness

from config import CHROMA_PATH, BGE_MODEL_PATH
from hello_deepseek import chat

# 准备检索组件，复用建好的库
model = SentenceTransformer(BGE_MODEL_PATH, trust_remote_code=True)
client = chromadb.PersistentClient(path=CHROMA_PATH)
col = client.get_or_create_collection(name="dify_docs")

# 父块仓库
PARENT_PATH = os.path.join(CHROMA_PATH, "parents.json")
with open(PARENT_PATH, encoding="utf-8") as f:
    PARENT_STORE = json.load(f)


# 父文档检索：子块召回 -> 回溯父块 -> 喂父块
def retrieve_and_generate(question, top_k=9):
    qv = model.encode(question, normalize_embeddings=True)
    result = col.query(query_embeddings=[qv.tolist()], n_results=top_k)
    child_metas = result["metadatas"][0]

    parents = []
    seen = set()
    for meta in child_metas:
        pid = meta.get("parent_id")
        if pid and pid in PARENT_STORE and pid not in seen:
            seen.add(pid)
            parents.append(PARENT_STORE[pid]["text"])

    lines = ["请根据下面资料回答，资料里没有就说不知道", "", "资料："]
    for i, d in enumerate(parents):
        lines.append(f"[{i+1}] {d}")
    lines.append("")
    lines.append(f"问题：{question}")
    prompt = "\n".join(lines)

    reply = chat([
        {"role": "system", "content": "你是Dify文档助手。"},
        {"role": "user", "content": prompt}
    ])
    return reply, parents


# 配置 DeepSeek 当裁判
key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".deepseek_key")
with open(key_file, encoding="utf-8") as f:
    api_key = f.read().strip()

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=api_key,
    base_url="https://api.deepseek.com",
    temperature=0,
)
judge = LangchainLLMWrapper(llm)

# 6 个评估问题
QUESTIONS = [
    "Dify 怎么通过 Docker Compose 部署？",
    "Dify 怎么创建一个知识库？",
    "Dify 的 API 里 dataset_id 是什么？",
    "怎么给 Dify 开发一个自定义插件？",
    "Dify CLI 有哪些常用命令？",
    "Dify 能不能帮我写小说？",
]


def main():
    samples = []
    print("父文档检索评估：子块召回 top_k=9 -> 回溯父块 -> 喂父块\n")
    for q in QUESTIONS:
        reply, docs = retrieve_and_generate(q)
        print(f"问：{q}")
        print(f"答：{reply[:80]}...")
        samples.append(SingleTurnSample(
            user_input=q,
            response=reply,
            retrieved_contexts=docs,
        ))

    dataset = EvaluationDataset(samples=samples)

    # 一次进程只调一次 evaluate，避免 Ragas 事件循环复用报错
    result = evaluate(dataset=dataset, metrics=[Faithfulness()], llm=judge)
    scores = result["faithfulness"]
    score = sum(scores) / len(scores)

    print("\n" + "=" * 60)
    print(f"父文档检索 Faithfulness = {score:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
