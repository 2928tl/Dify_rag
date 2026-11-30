"""P2 · RAG 第一个 demo：调用 DeepSeek 的 LLM（chat completion）

这是 RAG 五段流水线里「④ 生成 Generation」的基石 —— 先学会裸调 LLM，
后面才能把检索到的片段拼进 prompt 喂给它。

DeepSeek 的 API 兼容 OpenAI 格式，用 requests 直接 POST 即可，不用装 SDK。
接口：POST https://api.deepseek.com/chat/completions

跑法（先把你的 key 放进环境变量，避免写死在代码里）：
    export DEEPSEEK_API_KEY=sk-xxxx        # Git Bash / Linux / macOS
    ./.venv/Scripts/python.exe lessons/12_rag/hello_deepseek.py
"""
import json
import os
import sys

import requests


API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not API_KEY:
    key_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".deepseek_key")
    if os.path.exists(key_file):
        with open(key_file, encoding="utf-8") as f:
            API_KEY = f.read().strip()
if not API_KEY:
    print("没找到 key。请设置环境变量 DEEPSEEK_API_KEY，或在项目根目录放 .deepseek_key 文件。")
    sys.exit(1)

URL = "https://api.deepseek.com/chat/completions"


def chat(messages, model="deepseek-chat", temperature=0.0):
    """最小封装：发一轮对话，返回模型回复文本。"""
    resp = requests.post(
        URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": temperature,
        },
        timeout=60,
    )
    resp.raise_for_status()          # 非 200 直接抛异常
    data = resp.json()
    # 结构：data["choices"][0]["message"]["content"]
    return data["choices"][0]["message"]["content"]


if __name__ == "__main__":
    # 一个最简单的问题，验证链路通
    answer = chat([
        {"role": "system", "content": "你是宠物应用里的 AI 助手，回答要简洁。"},
        {"role": "user", "content": "养一只幼猫，每天应该喂几次？"},
    ])
    print("模型回答：")
    print(answer)
    print()
    print("提示：这个函数后面会直接复用到 RAG 的「生成」环节——")
    print("      到时候 system 里会拼进检索到的资料片段，让模型照着资料答。")
