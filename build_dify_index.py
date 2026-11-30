import gc
import json
import os
import chromadb
from sentence_transformers import SentenceTransformer
from config import TOP_LEVEL_URL, CHROMA_PATH, DOCS_ROOT, BGE_MODEL_PATH
from parse_mdx import parse_mdx


# 父文档检索的切块参数（子块做检索，父块喂模型）
PARENT_SIZE = 500   # 父块：喂给模型的完整段落
CHILD_SIZE = 120    # 子块：向量化检索用的小块


#切块（按句号聚合成指定大小的块，超长句硬切）
def chunk_text(text, chunk_size=CHILD_SIZE):
    chunks = []
    current = ""
    for sentence in text.split("。"):
        if sentence.strip() == "":
            continue
        piece = sentence + "。"
        if len(piece) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            for i in range(0, len(piece), chunk_size):
                chunks.append(piece[i:i+chunk_size])
        elif len(current) + len(piece) > chunk_size:
            chunks.append(current)
            current = piece
        else:
            current += piece
    if current:
        chunks.append(current)
    return chunks


# 父文档检索：先切大块（父块，喂模型），再把父块切小块（子块，做检索）
def chunk_with_parents(text, parent_size=PARENT_SIZE, child_size=CHILD_SIZE):
    """返回 (子块列表, 父块列表, 子块到父块的映射索引)。

    每个子块记录它属于哪个父块（parent_idx），检索命中小块后取回整块父块喂模型。
    """
    parents = chunk_text(text, chunk_size=parent_size)   # 大块
    children = []          # 小块
    child_to_parent = []   # children[i] 属于 parents[child_to_parent[i]]

    for pi, parent in enumerate(parents):
        subs = chunk_text(parent, chunk_size=child_size)
        for sub in subs:
            children.append(sub)
            child_to_parent.append(pi)

    return children, parents, child_to_parent


#遍历目录，收集所有的.mdx文件
def find_mdx_files(root):
    files=[]
    for dirpath,_,filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".mdx"):
                files.append(os.path.join(dirpath,name))
    return files

#文件路径-》网页链接
def path_to_url(file_path):
    rel = os.path.relpath(file_path, DOCS_ROOT)
    rel = rel.replace("\\","/")
    rel = rel.replace(".mdx","")
    return TOP_LEVEL_URL+rel

#清洗+切块+入库
def main():
    model = SentenceTransformer(BGE_MODEL_PATH, trust_remote_code=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    if "dify_docs" in [c.name for c in client.list_collections()]:
        client.delete_collection("dify_docs")

    col = client.get_or_create_collection(
        name="dify_docs",
        metadata={"hnsw:space": "cosine", "hnsw:sync_threshold": 100},
    )

    files = find_mdx_files(DOCS_ROOT)
    print(f"找到{len(files)}个.mdx文件\n")

    all_docs = []       # 子块（入库做检索）
    all_ids = []
    all_meta = []
    parent_store = {}   # parent_id -> 父块文本（存 JSON，检索时捞回喂模型）

    for i, fp in enumerate(files):
        try:
            text = parse_mdx(fp)
        except Exception as e:
            print(f"[跳过]{fp}解析失败:{e}")
            continue
        children, parents, child_to_parent = chunk_with_parents(text)  # 双层切块
        url = path_to_url(fp)       # 链接
        fname = os.path.basename(fp)  # 文件名

        for pi, ptext in enumerate(parents):
            parent_id = f"{fname}#p{pi}"
            parent_store[parent_id] = {"text": ptext, "source": url, "file": fname}

        for c, pi in zip(children, child_to_parent):
            if c.strip() == "":
                continue
            parent_id = f"{fname}#p{pi}"
            all_docs.append(c)
            all_ids.append(f"c{len(all_ids)}")
            all_meta.append({"source": url, "file": fname, "parent_id": parent_id})

    print(f"切出{len(all_docs)}个子块、{len(parent_store)}个父块，开始向量化入库")

    # 父块存到 JSON，作为检索后的正文仓库
    parent_path = os.path.join(CHROMA_PATH, "parents.json")
    with open(parent_path, "w", encoding="utf-8") as f:
        json.dump(parent_store, f, ensure_ascii=False)
    print(f"父块已保存到 {parent_path}")

    # 分批向量化+入库（只入子块）
    BATCH = 200
    for start in range(0, len(all_docs), BATCH):
        docs_bath = all_docs[start:start+BATCH]
        ids_bath = all_ids[start:start+BATCH]
        meta_bath = all_meta[start:start+BATCH]
        embs = [model.encode(d, normalize_embeddings=True).tolist() for d in docs_bath]
        col.add(ids=ids_bath, documents=docs_bath, embeddings=embs, metadatas=meta_bath)
        print(f"已入库{start + len(docs_bath)}/{len(all_docs)}块")
    del client
    gc.collect()
    print("\n全部入库完成")
    print(f"应入库{len(all_docs)}块 / 实际{col.count()}块")

if __name__=="__main__":
    main()