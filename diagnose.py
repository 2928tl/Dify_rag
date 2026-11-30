#测试脚本
"""诊断：看「插件开发」问题的检索前 10 名，定位召回不足的原因"""
import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_PATH, BGE_MODEL_PATH

model = SentenceTransformer(BGE_MODEL_PATH, trust_remote_code=True)
client = chromadb.PersistentClient(path=CHROMA_PATH)
col = client.get_or_create_collection(name="dify_docs")

def search(question, top_k=10):
    qv = model.encode(question, normalize_embeddings=True)
    result = col.query(query_embeddings=[qv.tolist()], n_results=top_k)
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    return docs, metas

questions = [
    "怎么给 Dify 开发一个自定义插件？",
    "Dify CLI 有哪些常用命令？",
]

for q in questions:
    docs, metas = search(q, top_k=10)
    print("=" * 60)
    print(f"问题：{q}\n")
    for i, (d, m) in enumerate(zip(docs, metas), start=1):
        print(f"[{i}] {d[:50]}...   ← {m['source']}")
    print()
