# validate_dataset.py —— 定位让 align_dataset 崩掉的坏样本
import json, sys
TRAIN   = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json"
INFO    = r"F:\BS\docs_lm_ko\llama_factory_data\dataset_info.json"
KEY     = "ko_doc_train_aug"

info = json.load(open(INFO, encoding="utf-8"))
print("=== dataset_info 声明 ===")
print(json.dumps(info.get(KEY, "!!KEY不存在!!"), ensure_ascii=False, indent=2))

data = json.load(open(TRAIN, encoding="utf-8"))
print(f"\n总条数 = {len(data)}")

bad = []
for i, item in enumerate(data):
    r = []
    if not isinstance(item, dict):
        bad.append((i, "不是dict", item)); continue
    msgs = item.get("messages")
    if msgs is None: r.append("messages=None")
    elif not isinstance(msgs, list) or len(msgs)==0: r.append("messages空")
    else:
        for j,m in enumerate(msgs):
            if not isinstance(m,dict): r.append(f"messages[{j}]非dict"); break
            if m.get("content") is None: r.append(f"messages[{j}].content=None"); break
            if m.get("role") is None: r.append(f"messages[{j}].role=None"); break
    if "images" in item:
        imgs = item["images"]
        if imgs is None: r.append("images=None")
        elif isinstance(imgs,list):
            if any(x is None or not isinstance(x,str) or x.strip()=="" for x in imgs):
                r.append("images含None/空串")
        else: r.append("images非list")
    if r: bad.append((i,"; ".join(r),item))

print(f"\n=== 坏样本数 = {len(bad)} ===")
for idx,why,item in bad[:30]:
    print(f"[idx {idx}] {why} | keys={list(item.keys()) if isinstance(item,dict) else type(item).__name__}")
if not bad:
    print("样本字段都合法 → 问题在 dataset_info 列名映射，核对 columns 与实际字段。")