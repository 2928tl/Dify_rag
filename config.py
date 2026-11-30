import os

# ⚠️ 请改成你自己的路径
DOCS_ROOT = r"F:\Learn\github\dataset\dify-docs\zh"   # dify-docs 仓库的 zh 目录
CHROMA_PATH = r"F:\Learn\chroma_dify"                  # 向量库存放位置（不要用中文路径）
CHUNK_SIZE = 200
TOP_LEVEL_URL = "https://docs.dify.ai/"

# 本地已下载好的 bge-m3 目录
LOCAL_BGE_MODEL = r"F:\bge-m3-local"
# 网上仓库 ID：本地没有时，SentenceTransformer 会去 Hugging Face 下载
HF_BGE_MODEL = "BAAI/bge-m3"


def resolve_model_path():
    """本地有模型就用本地，没有才回退到网上下载。"""
    env_path = os.environ.get("BGE_MODEL_PATH")   # ① 环境变量优先级最高
    if env_path:
        return env_path
    if os.path.isdir(LOCAL_BGE_MODEL):            # ② 本地目录存在 → 用本地
        return LOCAL_BGE_MODEL
    return HF_BGE_MODEL                            # ③ 都没有 → 网上 ID


BGE_MODEL_PATH = resolve_model_path()
