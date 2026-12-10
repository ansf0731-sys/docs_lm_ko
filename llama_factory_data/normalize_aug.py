# -*- coding: utf-8 -*-
"""把 ko_doc_qa_train_aug.json 统一成 OpenAI messages(role/content) 风格。
混合格式(顶层messages / 顶层conversations) -> 全部归一为 messages。
备份原文件为 .bak 后就地覆盖。"""
import json, shutil, os

PATH = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json"

ROLE_MAP = {"human": "user", "user": "user",
            "gpt": "assistant", "assistant": "assistant",
            "system": "system"}

def to_messages(item):
    # 已经是 messages 风格
    if isinstance(item.get("messages"), list):
        out = []
        for m in item["messages"]:
            r = m.get("role", "user")
            out.append({"role": ROLE_MAP.get(r, r), "content": m.get("content", "")})
        return out
    # conversations / from / value 风格
    conv = item.get("conversations")
    out = []
    for m in conv:
        r = m.get("from", "human")
        out.append({"role": ROLE_MAP.get(r, "user"), "content": m.get("value", "")})
    return out

shutil.copy(PATH, PATH + ".bak")

with open(PATH, encoding="utf-8") as f:
    data = json.load(f)

fixed = 0
for it in data:
    has_messages_top = isinstance(it.get("messages"), list)
    msgs = to_messages(it)
    new_it = {"messages": msgs}
    if "images" in it:
        new_it["images"] = it["images"]
    it.clear(); it.update(new_it)
    if not has_messages_top:
        fixed += 1

with open(PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

# 自检
with open(PATH, encoding="utf-8") as f:
    chk = json.load(f)
bad = sum(1 for x in chk if not isinstance(x.get("messages"), list) or not x["messages"])
print(f"总条数={len(chk)}  本次被改写(conversations->messages)={fixed}  仍无messages={bad}")
print("首条role取值=", [m["role"] for m in chk[0]["messages"]])
print("末条role取值=", [m["role"] for m in chk[-1]["messages"]])
