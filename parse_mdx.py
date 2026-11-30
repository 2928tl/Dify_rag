import re


def clean_frontmatter(text):
    #去掉开头
    if text.startswith("---"):                      #判断文件是不是以---开头
        end = text.find("\n---",3)                      #从第3个开始找换行后的---
        if end !=-1:
            return text[end+4:]                     #跳过结束标记\n---和他后面的换行，返回正文
    return text

#去掉<>标签保留标签内的文字
def clean_jsx(text):
    return re.sub(r"<[^>]+>","",text)   #匹配以<开头总监不是>以>结尾的，把这些符号替换为空

#去掉常见的Markdown符号
def clean_markdown(text):
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)      #先处理加粗和`代码`
    text = re.sub(r"`(.+?)`", r"\1", text)  # `代码` -> 代码
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)  # 只删行首的标题号(1~6个#), 正文里的#保留
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"!\[.*?\(.*?\)", r"", text)
    text = re.sub(r"\[(.+?)]\(.*?\)", r"\1", text)  # [文字](链接) -> 文字
    return text

#读一个.mdx，洗干净，返回纯文本
def parse_mdx(path):
    with open(path,encoding="utf-8") as f:
        text = f.read()
    text = clean_frontmatter(text)
    text = clean_jsx(text)
    text = clean_markdown(text)
    return text

if __name__ == "__main__":
    path = r"F:\Learn\github\dateset\dify-docs\zh\quick-start.mdx"
    result = parse_mdx(path)
    print("=== 清洗后的前 40 行 ===\n")
    print("\n".join(result.split("\n")[:40]))