
# -*- coding: utf-8 -*-
# 给缺少 <image> 占位符的样本，按图片数补占位符（每张图一个 <image> token）。
# 就地修改训练集文件。运行：python clean_image_tokens.py
import json

PATH = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json"

def get_images(item):
    for k in ("images", "image"):
        v = item.get(k)
        if isinstance(v, list) and len(v) > 0:
            return v
        if isinstance(v, str) and v.strip():
            return [v]
    return []

def ensure_placeholder_sharegpt(item, n):
    for key in ("messages", "conversations"):
        msgs = item.get(key)
        if not isinstance(msgs, list):
            continue
        for m in msgs:
            role = (m.get("role") or m.get("from") or "").lower()
            if role in ("user", "human"):
                field = "content" if "content" in m else "value"
                txt = m.get(field, "")
                if "<image>" in txt:           # 已有占位符，信任人工排版，不动
                    return False
                m[field] = "<image>\n" * n + txt
                return True
    return False

def ensure_placeholder_alpaca(item, n):
    instr = item.get("instruction", ""); inp = item.get("input", "")
    if "<image>" not in instr and "<image>" not in inp:
        item["instruction"] = "<image>\n" * n + instr
        return True
    return False

def fix_one(item, n):
    if ("messages" in item) or ("conversations" in item):
        return ensure_placeholder_sharegpt(item, n)
    return ensure_placeholder_alpaca(item, n)

def count_tokens(item):
    return json.dumps(item, ensure_ascii=False).count("<image>")

def main():
    data = json.load(open(PATH, encoding="utf-8"))
    fixed, problems = 0, []
    for i, item in enumerate(data):
        imgs = get_images(item)
        if not imgs:
            if count_tokens(item) > 0:
                problems.append((i, "无图却有占位符"))
            continue
        n = len(imgs)
        if fix_one(item, n):
            fixed += 1
        if count_tokens(item) != n:
            problems.append((i, "图片%d个/占位符%d个" % (n, count_tokens(item))))
    if problems:
        print("[WARN] 仍有 %d 条图片数与占位符数不等，需人工核对(建议剔除):" % len(problems))
        for i, msg in problems[:20]:
            print("   index %d -> %s" % (i, msg))
    json.dump(data, open(PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[OK] 共%d条，补占位符%d条，写回 %s" % (len(data), fixed, PATH))

main()
