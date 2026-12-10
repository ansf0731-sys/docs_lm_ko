import json, os, torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from eval_metrics import evaluate_qa   # 用你修好的模糊匹配版本

QA_JSON  = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa.json"
PAGE_DIR = r"F:\BS\docs_lm_ko\outputs\pages"
MERGED   = r"F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc"   # 合并后模型
OUT_JSON = r"F:\BS\docs_lm_ko\outputs\evidence\eval_merged_result.json"

# 直接加载合并好的完整模型，不会再有 adapter key 报错
processor = AutoProcessor.from_pretrained(MERGED, trust_remote_code=True)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MERGED, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)

with open(QA_JSON, encoding="utf-8") as f:
    qa_list = json.load(f)

records = []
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

    out = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=False,  # 关闭随机采样，保证结果稳定
        temperature=0.1,  # 降低随机性，让它更确定
        repetition_penalty=1.2  # 防止它一直重复废话
    )
    gen = out[0][inputs.input_ids.shape[1]:]
    pred = processor.decode(gen, skip_special_tokens=True).strip()
    import re

    pred = re.sub(r'[^\w\s%가-힣]', '', pred)  # 只保留韩文、字母、数字和%，去掉所有标点
    pred = pred.strip()

    print(f"Q{item['id']} | 问: {item['question']}")
    print(f"      | 答: {pred}")
    print(f"      | 标准: {item['answer']}\n")
    records.append({"pred": pred, "answer": item["answer"]})

result = evaluate_qa(records)
print("=== 合并模型评估结果 ===")
print(json.dumps(result, ensure_ascii=False, indent=2))

os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"metrics": result, "details": records}, f, ensure_ascii=False, indent=2)
print("明细已存:", OUT_JSON)