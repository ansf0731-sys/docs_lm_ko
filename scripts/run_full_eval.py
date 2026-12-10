import json, os, re, unicodedata, argparse
import torch
from Levenshtein import ratio as lev_ratio
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# ================= 路径配置 =================
QA_JSON  = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa.json"
PAGE_DIR = r"F:\BS\docs_lm_ko\outputs\pages"
OUT_DIR  = r"F:\BS\docs_lm_ko\outputs\evidence"
BASE_ID  = "Qwen/Qwen2-VL-2B-Instruct"
# LoRA合并模型路径(没有就留空字符串)
MERGED_PATH = r"F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc"

def normalize_text(s):
    if not s: return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', '', s)
    return s.strip().lower()

def calculate_metrics(pred, gold_list):
    pred_norm = normalize_text(pred)
    em = 0.0; anls = 0.0; fuzzy = 0.0
    if isinstance(gold_list, str): gold_list = [gold_list]
    for gold in gold_list:
        g = normalize_text(gold)
        if pred_norm == g: em = 1.0
        sim = lev_ratio(pred_norm, g)
        anls = max(anls, sim if sim >= 0.5 else 0.0)
        fuzzy = max(fuzzy, sim)
    return em, anls, fuzzy

def load_data():
    with open(QA_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list): return raw
    if isinstance(raw, dict):
        for k in ['data','questions','items','annotations']:
            if k in raw and isinstance(raw[k], list): return raw[k]
        v = list(raw.values())[0]
        return v if isinstance(v, list) else []
    return []

def load_model(use_merged):
    model_id = MERGED_PATH if (use_merged and os.path.isdir(MERGED_PATH)) else BASE_ID
    print(f"[加载模型] {model_id}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    ).eval()
    return processor, model, model_id

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", action="store_true", help="使用LoRA合并模型,不加则跑zero-shot基线")
    args = ap.parse_args()

    data = load_data()
    print(f"共加载 {len(data)} 条数据")
    processor, model, model_id = load_model(args.merged)

    results = []
    total_em = total_anls = total_fuzzy = 0.0

    for i, item in enumerate(data):
        q_id = item.get('id', i+1)
        question = item.get('question', '')
        answers = item.get('answer', item.get('answers', []))
        page = item.get('page', '')
        img_path = os.path.join(PAGE_DIR, page)

        if not os.path.exists(img_path):
            print(f"[跳过] Q{q_id}: 图片不存在 {img_path}")
            continue

        messages = [{"role":"user","content":[
            {"type":"image","image":img_path},
            {"type":"text","text":f"질문에 한국어로 간결한 단어 또는 숫자만으로 답하세요: {question}"}
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, _ = process_vision_info(messages)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        gen = out[0][inputs.input_ids.shape[1]:]
        pred = processor.decode(gen, skip_special_tokens=True).strip()

        em, anls, fuzzy = calculate_metrics(pred, answers)
        total_em += em; total_anls += anls; total_fuzzy += fuzzy

        print(f"Q{q_id} | 问:{question[:18]}..")
        print(f"   | 标答:{answers}")
        print(f"   | 预测:{pred[:40]}")
        print(f"   | EM={em} ANLS={anls:.2f} Fuzzy={fuzzy:.2f}")
        print("-"*35)

        results.append({"id":q_id,"question":question,"answer":answers,
                        "prediction":pred,"page":page,
                        "EM":em,"ANLS":round(anls,4),"Fuzzy":round(fuzzy,4)})

    n = len(results) if results else 1
    summary = {
        "model": model_id,
        "EM": round(total_em/n,4),
        "ANLS": round(total_anls/n,4),
        "Fuzzy": round(total_fuzzy/n,4),
        "count": len(results)
    }
    print("\n=== 最终统计 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    os.makedirs(OUT_DIR, exist_ok=True)
    tag = "merged" if args.merged else "baseline"
    out_file = os.path.join(OUT_DIR, f"full_eval_{tag}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"summary":summary,"details":results}, f, ensure_ascii=False, indent=2)
    print(f"明细已存: {out_file}")

if __name__ == "__main__":
    main()