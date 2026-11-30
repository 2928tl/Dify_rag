import os

# ⚠️ 请改成你自己的路径
DOCS_ROOT = r"F:\Learn\github\dataset\dify-docs\zh"   # dify-docs 仓库的 zh 目录
CHROMA_PATH = r"F:\Learn\chroma_dify"                  # 向量库存放位置（不要用中文路径）
CHUNK_SIZE = 200
TOP_LEVEL_URL = "https://docs.dify.ai/"
BGE_MODEL_PATH = os.environ.get("BGE_MODEL_PATH", "BAAI/bge-m3")
