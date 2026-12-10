import sys, os
# 强制把当前脚本所在的文件夹加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json, torch, re, unicodedata
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# ============ 评估指标代码（直接内置，不再需要外部导入） ============
def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def exact_match(pred: str, golds) -> float:
    p = normalize(pred)
    return max((1.0 if p == normalize(g) else 0.0) for g in golds)

def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]

def anls(pred: str, golds, theta=0.5) -> float:
    p = normalize(pred)
    scores = []
    for g in golds:
        g = normalize(g)
        dist = levenshtein_distance(p, g)
        l = max(len(p), len(g))
        s = 1.0 - (dist / l) if l > 0 else 1.0
        scores.append(s if s >= theta else 0.0)
    return max(scores)

def evaluate(preds_golds):
    ems, anls_scores = [], []
    for pred, golds in preds_golds:
        ems.append(exact_match(pred, golds))
        anls_scores.append(anls(pred, golds))
    return {"EM": round(sum(ems)/len(ems), 4),
            "ANLS": round(sum(anls_scores)/len(anls_scores), 4)}
# ==================================================================

# ============ 模型加载与推理评估 ============
QA_JSON = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa.json"
PAGE_DIR = r"F:\BS\docs_lm_ko\outputs\pages"
LORA_PATH = r"F:\BS\docs_lm_ko\outputs\lora_qwen2vl_ko_doc"

print("正在加载模型和 LoRA 权重...")
model_id = "Qwen/Qwen2-VL-2B-Instruct"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
)
model.load_adapter(LORA_PATH)

with open(QA_JSON, encoding="utf-8") as f:
    qa_list = json.load(f)

preds_golds = []
print("开始评估...")
for item in qa_list:
    img_path = os.path.join(PAGE_DIR, item["page"])
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": img_path},
            {"type": "text", "text": f"질문에 한국어로 간결하게 답하세요: {item['question']}"}
        ]
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")

    out = model.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.7, top_p=0.9)
    gen = out[0][inputs.input_ids.shape[1]:]
    pred = processor.decode(gen, skip_special_tokens=True).strip()
    print(f"Q{item['id']}: {pred}")
    preds_golds.append((pred, item["answer"]))

result = evaluate(preds_golds)
print("\n=== LoRA 微调后评估结果 ===")
print(json.dumps(result, ensure_ascii=False, indent=2))