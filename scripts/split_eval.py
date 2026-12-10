import json, os, random
DATA = r"F:\BS\docs_lm_ko\llama_factory_data"
SRC  = os.path.join(DATA, "ko_doc_qa_train_aug.json")

def load_any(p):
    t = open(p, encoding="utf-8").read().strip()
    if t.startswith("["):
        return json.loads(t), "json"
    return [json.loads(l) for l in t.splitlines() if l.strip()], "jsonl"

rows, fmt = load_any(SRC)
random.seed(20261105); random.shuffle(rows)
n_eval = max(1, int(round(len(rows) * 0.2)))
ev, tr = rows[:n_eval], rows[n_eval:]

def dump(p, r):
    with open(p, "w", encoding="utf-8") as f:
        if fmt == "json":
            json.dump(r, f, ensure_ascii=False, indent=2)
        else:  # 跟原始一致写 jsonl，dataset_info.json 不用改 formatting
            for x in r:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")

dump(os.path.join(DATA, "ko_doc_qa_train_split.json"), tr)
dump(os.path.join(DATA, "ko_doc_qa_eval.json"), ev)
print(f"total={len(rows)} fmt={fmt} train={len(tr)} eval={len(ev)}")