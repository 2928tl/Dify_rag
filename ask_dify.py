import sys
import os
import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_PATH, BGE_MODEL_PATH

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hello_deepseek import chat


model = SentenceTransformer(BGE_MODEL_PATH,trust_remote_code=True)
client= chromadb.PersistentClient(path=CHROMA_PATH)
col=client.get_or_create_collection(name="dify_docs")

def ask(question,top_k=3):
    qv = model.encode(question,normalize_embeddings=True)
    result=col.query(query_embeddings=[qv.tolist()],n_results=top_k)

    docs = result["documents"][0]
    metas=result["metadatas"][0]

    #拼接prompt
    lines = ["请根据下面的资料回答，资料里面没有的就说不知道。","","资料:"]
    for i,d in enumerate(docs):
        src=metas[i]["source"]
        lines.append(f"[{i+1}] (来源:{src}){d}")
    lines.append("")
    lines.append(f"问题：{question}")

    reply=chat([
        {"role":"system","content":"你是Dify文档助手，回答时请引用资料里的来源。"},
        {"role":"user","content":"\n".join(lines)},
    ])
    return reply,docs,metas

if __name__=="__main__":
    if len(sys.argv)<2:
        print("用法:python ask_dify.py \"你的问题\"")
        sys.exit(1)
    q=sys.argv[1]
    reply,docs,metas = ask(q)

    print("\n"+"="*60)
    print(f"问题:{q}\n")
    print("检索到的资料:")
    for i,d in enumerate(docs):
        print(f"[{i+1}] {d[:60]}...")
        print(f"来源:{metas[i]['source']}")
    print("模型回答:")
    print(reply)