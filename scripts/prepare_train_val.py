import json, os, random

QA_JSON   = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa.json"
TRAIN_OUT = r"F:\BS\docs_lm_ko\data\train\train.jsonl"
VAL_OUT   = r"F:\BS\docs_lm_ko\data\val\val.jsonl"
PAGE_DIR  = r"F:\BS\docs_lm_ko\outputs\pages"

with open(QA_JSON, encoding="utf-8") as f:
    items = json.load(f)

random.seed(42)
random.shuffle(items)
split = max(1, int(len(items) * 0.8))
train_items, val_items = items[:split], items[split:]

def write_jsonl(items, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            img = os.path.join(PAGE_DIR, it["page"]).replace("\\", "/")
            if not os.path.exists(img):
                continue
            rec = {
                "conversations": [
                    {"from": "user",      "value": "<image>\n질문에 한국어로 간결하게 답하세요: " + it["question"]},
                    {"from": "assistant", "value": it["answer"][0]}
                ],
                "images": [img]
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print("wrote", n, "->", path)

write_jsonl(train_items, TRAIN_OUT)
write_jsonl(val_items, VAL_OUT)