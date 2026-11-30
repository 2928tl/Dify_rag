import gc
import os
import chromadb
from sentence_transformers import SentenceTransformer
from config import TOP_LEVEL_URL, CHUNK_SIZE, CHROMA_PATH, DOCS_ROOT, BGE_MODEL_PATH
from parse_mdx import parse_mdx


#配置



#切块
def chunk_text(text,chunk_size=CHUNK_SIZE):
    chunks = []
    current=""
    for sentence in text.split("。"):
        if sentence.strip()=="":
            continue
        piece=sentence+"。"
        if len(piece)>chunk_size:
            if current:
                chunks.append(current)
                current=""
            for i in range(0,len(piece),chunk_size):
                chunks.append(piece[i:i+chunk_size])
        elif len(current)+len(piece)>chunk_size:
            chunks.append(current)
            current=piece
        else:
            current+=piece
    if current:
        chunks.append(current)
    return chunks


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
    model = SentenceTransformer(BGE_MODEL_PATH,trust_remote_code=True)
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    if "dify_docs" in [c.name for c in client.list_collections()]:
        client.delete_collection("dify_docs")

    col = client.get_or_create_collection(
        name="dify_docs",
        metadata={"hnsw:space":"cosine","hnsw:sync_threshold":100},
    )

    files = find_mdx_files(DOCS_ROOT)
    print(f"找到{len(files)}个.mdx文件\n")

    all_docs=[]
    all_ids=[]
    all_meta=[]
    for i ,fp in enumerate(files):
        try:
            text = parse_mdx(fp)
        except Exception as e:
            print(f"[跳过]{fp}解析失败:{e}")
            continue
        chunks = chunk_text(text)   #切块
        url = path_to_url(fp)       #链接
        fname = os.path.basename(fp) #文件名
        for c in chunks:
            if c.strip()=="":
                continue
            all_docs.append(c)
            all_ids.append(f"c{len(all_ids)}")
            all_meta.append({"source":url,"file":fname})
    print(f"切出{len(all_docs)}块，开始向量化入库")

    #分批向量化+入库
    BATCH=200
    for start in range(0,len(all_docs),BATCH):
        docs_bath = all_docs[start:start+BATCH]
        ids_bath = all_ids[start:start+BATCH]
        meta_bath = all_meta[start:start+BATCH]
        embs = [model.encode(d,normalize_embeddings=True).tolist() for d in docs_bath]
        col.add(ids=ids_bath,documents=docs_bath,embeddings=embs,metadatas=meta_bath)
        print(f"已入库{start + len(docs_bath)}/{len(all_docs)}块")
    del client
    gc.collect()
    print("\n全部入库完成")
    print(f"应入库{len(all_docs)}块 / 实际{col.count()}块")

if __name__=="__main__":
    main()