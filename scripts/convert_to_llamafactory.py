# -*- coding: utf-8 -*-
"""
convert_to_llamafactory.py  (覆盖用 / 绝对路径 / 自适应字段)
功能: 把多路线数据合并成 LlamaFactory 可用的 ko_doc_qa_train_aug.json
路线:
  ① CORD-v2          (收据/票据域, 可选, 转好后放 _cord.jsonl 自动并入)
  ③ 自有页面自增广    (_self.jsonl)
  ④ ChartQA          (_chart.jsonl)
  ⑤ 现有16条 paraphrase (读原始 train.json)
产物: llama_factory_data/ko_doc_qa_train_aug.json
"""
import os, json

# ==== 全局路径(绝对, 不再依赖当前工作目录) ====
ROOT     = r"F:\BS\docs_lm_ko"
SRC_FILE = os.path.join(ROOT, "data", "train", "ko_doc_qa_train.json")  # 原始16条真实位置
OUT_DIR  = os.path.join(ROOT, "llama_factory_data")
OUT_JSON = os.path.join(OUT_DIR, "ko_doc_qa_train_aug.json")
os.makedirs(OUT_DIR, exist_ok=True)


def load_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dump_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_qa(it):
    """自适应三种结构, 永远返回 (question:str, answer:str) —— 不再 KeyError"""
    # 1) sharegpt: conversations
    if "conversations" in it:
        conv = it["conversations"]
        return conv[0]["value"], conv[1]["value"]
    # 2) alpaca: instruction(+input)/output
    if "output" in it and ("instruction" in it or "input" in it):
        q = (it.get("instruction", "") + " " + it.get("input", "")).strip()
        return q, it["output"]
    # 3) 扁平: question/answer(或 answers)
    q = it.get("question", "")
    a = it.get("answer", it.get("answers", ""))
    if isinstance(a, list):
        a = a[0] if a else ""
    return q, a


def to_sharegpt(q, a, images=None):
    """统一转成 LlamaFactory sharegpt(messages) 格式"""
    item = {"messages": [
        {"role": "user",      "content": q},
        {"role": "assistant", "content": a},
    ]}
    if images:
        item["images"] = images
    return item


def src_paraphrase(src_file=SRC_FILE):
    """路线⑤: 读原始数据 -> 规范化成 sharegpt (paraphrase 可在此扩展)"""
    base = (json.load(open(src_file, encoding="utf-8"))
            if src_file.endswith(".json") else load_jsonl(src_file))
    out = []
    for it in base:
        q, a = _extract_qa(it)              # 自适应取数, 不再 KeyError: conversations
        ims = it.get("images", [])
        out.append(to_sharegpt(q, a, ims))
    print(f"[src_paraphrase] 生成 {len(out)} 条  <- {src_file}")
    return out


def merge_all():
    all_rows = []

    # ⑤ 原始 16 条规范化
    all_rows += src_paraphrase()

    # ③ 自增广
    self_p = os.path.join(OUT_DIR, "_self.jsonl")
    r = load_jsonl(self_p); all_rows += r
    if r: print(f"[self_aug] 生成 {len(r)} 条  <- {self_p}")

    # ④ ChartQA
    chart_p = os.path.join(OUT_DIR, "_chart.jsonl")
    r = load_jsonl(chart_p); all_rows += r
    if r: print(f"[chartqa]  生成 {len(r)} 条  <- {chart_p}")

    # ① CORD-v2 (转好后放 _cord.jsonl 自动并入)
    cord_p = os.path.join(OUT_DIR, "_cord.jsonl")
    r = load_jsonl(cord_p); all_rows += r
    if r: print(f"[cord-v2]  生成 {len(r)} 条  <- {cord_p}")

    # 写总文件
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, ensure_ascii=False, indent=2)
    print(f"\n=== 合并完成: 共 {len(all_rows)} 条 -> {OUT_JSON} ===")
    return len(all_rows)


if __name__ == "__main__":
    merge_all()
