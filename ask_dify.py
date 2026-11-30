import sys
import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_PATH, BGE_MODEL_PATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hello_deepseek import chat


model = SentenceTransformer(BGE_MODEL_PATH, trust_remote_code=True)
client = chromadb.PersistentClient(path=CHROMA_PATH)
col = client.get_or_create_collection(name="dify_docs")

# 加载父块仓库（build 时生成的 parents.json，仅父文档检索模式用）
PARENT_PATH = os.path.join(CHROMA_PATH, "parents.json")
with open(PARENT_PATH, encoding="utf-8") as f:
    PARENT_STORE = json.load(f)


def ask(question, top_k=9, use_parent=False):
    """检索 + 生成。

    use_parent=False：单层小块直接喂模型（稳定方案，Faithfulness 约 0.88）。
    use_parent=True ：子块召回 -> 回溯父块 -> 喂父块（回答更连贯，略低约 0.03）。
    """
    qv = model.encode(question, normalize_embeddings=True)
    result = col.query(query_embeddings=[qv.tolist()], n_results=top_k)

    child_docs = result["documents"][0]
    child_metas = result["metadatas"][0]

    if use_parent:
        # 命中子块 -> 按 parent_id 回溯父块（去重）
        parents = []
        seen = set()
        for meta in child_metas:
            pid = meta.get("parent_id")
            if pid and pid in PARENT_STORE and pid not in seen:
                seen.add(pid)
                parents.append(PARENT_STORE[pid])
        docs = [p["text"] for p in parents]
        metas = [{"source": p["source"]} for p in parents]
    else:
        docs = child_docs
        metas = child_metas

    # 拼接 prompt
    lines = ["请根据下面的资料回答，资料里面没有的就说不知道。", "", "资料:"]
    for i, d in enumerate(docs):
        src = metas[i].get("source", "")
        lines.append(f"[{i+1}] (来源:{src}){d}")
    lines.append("")
    lines.append(f"问题：{question}")

    reply = chat([
        {"role": "system", "content": "你是Dify文档助手，回答时请引用资料里的来源。"},
        {"role": "user", "content": "\n".join(lines)},
    ])
    return reply, docs, metas


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python ask_dify.py \"你的问题\" [--parent]")
        print("      --parent  开启父文档检索（子块召回 + 回溯父块）")
        sys.exit(1)

    q = sys.argv[1]
    use_parent = "--parent" in sys.argv

    reply, docs, metas = ask(q, use_parent=use_parent)

    mode = "父文档检索" if use_parent else "单层小块"
    print("\n" + "=" * 60)
    print(f"问题: {q}")
    print(f"模式: {mode}\n")
    print(f"检索到 {len(docs)} 块:")
    for i, d in enumerate(docs):
        print(f"[{i+1}] {d[:60]}...")
        print(f"来源: {metas[i].get('source', '')}")
    print("模型回答:")
    print(reply)
