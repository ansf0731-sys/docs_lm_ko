import json

files = [
    r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json",
    r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_eval.json",
]

def img_name(item):
    im = item.get("images")
    if isinstance(im, list) and im:
        x = im[0]
    else:
        x = item.get("page", "")
    return str(x).strip()

for path in files:
    data = json.load(open(path, encoding="utf-8"))
    clean = [d for d in data if img_name(d)]
    removed = len(data) - len(clean)
    json.dump(clean, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{path}: 原{len(data)} → 清洗后{len(clean)} (删{removed})")