import json, shutil, os
from collections import Counter

SRC = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json"

# content 可能是 str，也可能是多模态 list -> 拉平成文本，图片占位统一成 <image>
def flatten(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        p = []
        for x in c:
            if isinstance(x, dict):
                if x.get("type") == "image":   p.append("<image>")
                elif x.get("type") == "text":  p.append(x.get("text", ""))
            elif isinstance(x, str):
                p.append(x)
        return "\n".join(s for s in p if s)
    return str(c)

# role 归一：system 丢弃，user->human，assistant->gpt
ROLE = {"user": "human", "assistant": "gpt", "human": "human", "gpt": "gpt", "system": None}

def normalize(t):
    if "conversations" in t:                      # 已是目标格式
        conv = t["conversations"]
    else:                                          # messages -> conversations
        conv = []
        for m in t.get("messages", []):
            r = ROLE.get(m.get("role"))
            if r is None:                          # 跳过 system
                continue
            conv.append({"from": r, "value": flatten(m.get("content", ""))})
    out = {"conversations": conv, "images": t.get("images", [])}
    return out

data = json.load(open(SRC, encoding="utf-8"))
print("BEFORE", len(data), Counter(tuple(sorted(x.keys())) for x in data))

fixed = [normalize(t) for t in data]

# 安全网：覆盖前先备份，并校验条数不丢、每条都含非空对话
assert len(fixed) == len(data), "条数变了，中止"
bad = sum(1 for x in fixed if len(x["conversations"]) < 2)
if bad:
    print(f"[WARN] {bad} 条对话不足2轮(可能被判定异常)，仍会写回，请留意")

shutil.copy(SRC, SRC + ".bak")                    # 原文件备份为 .bak
json.dump(fixed, open(SRC, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("AFTER ", len(fixed), Counter(tuple(sorted(x.keys())) for x in fixed))
print("saved ->", SRC, "| backup ->", SRC + ".bak")