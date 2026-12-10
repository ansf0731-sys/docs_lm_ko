import json, os

TRAIN = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json"
QA    = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_eval.json"
PAGES = r"F:\BS\docs_lm_ko\outputs\pages"

idx = {}
for r, _, fs in os.walk(PAGES):
    for p in fs:
        if p.lower().endswith(".png"):
            idx[p.lower()] = os.path.join(r, p)

def img_name(item):
    im = item.get("images")
    if isinstance(im, list) and im:
        x = im[0]
    else:
        x = item.get("page", "")
    return str(x).replace("\\", "/").split("/")[-1]

targets = [
    ("TRAIN", TRAIN),
    ("EVAL", QA),
]

for tag, path in targets:
    if not os.path.exists(path):
        print(f"\n[{tag}] 文件不存在:", path)
        continue
    try:
        data = json.load(open(path, encoding="utf-8"))
    except Exception as e:
        print(f"\n[{tag}] 读取失败:", e)
        continue
    miss = [img_name(d) for d in data if img_name(d).lower() not in idx]
    print(f"\n[{tag}] 条数={len(data)}  图缺失={len(miss)}  可用={len(data)-len(miss)}")
    print("样例缺失图名(去重前20):", sorted(set(miss))[:20])

print("\npages 实际文件(前30):", sorted(os.path.basename(v) for v in list(idx.values()))[:30])