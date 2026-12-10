import json, os, time, torch
from eval_metrics import evaluate
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from eval_metrics import evaluate

QA_JSON   = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa.json"
PAGE_DIR  = r"F:\BS\docs_lm_ko\outputs\pages"
# ↓↓↓ 改成你这次 export 的目录（带 _v3），别再用旧的
MERGED    = r"F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4"

# ===== 身份校验：先证明读的是新模型 =====
print("[CHECK] MERGED ==", MERGED)
sf = os.path.join(MERGED, "model-00001-of-00003.safetensors")
if not os.path.exists(sf):
    sf = next((os.path.join(MERGED,f) for f in os.listdir(MERGED) if f.endswith(".safetensors")), None)
if sf is None:
    raise SystemExit("[FATAL] merged 目录里没有任何 safetensors —— 你还没 export 就跑 eval 了！")
print("[CHECK] 权重文件 =", sf)
print("[CHECK] 修改时间 =", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(sf))))
print("[CHECK] 大小(GB) =", round(os.path.getsize(sf)/1e9, 3))
# 这个时间必须是“刚刚 export 的时间”，若是 16:18/16:49 这种旧时间 = 还在评旧模型
# =====================================

processor = AutoProcessor.from_pretrained(MERGED)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MERGED, torch_dtype=torch.bfloat16, device_map="auto")

with open(QA_JSON, encoding="utf-8") as f:
    qa = json.load(f)

pg = []
for it in qa:
    img = f"{PAGE_DIR}/{it['page']}"
    messages = [{"role":"user","content":[
        {"type":"image","image":img},
        {"type":"text","text":f"질문에 한국어로 간결하게 답하세요: {it['question']}"}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images,_ = process_vision_info(messages)
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=64)
    pred = processor.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    print(f"Q{it['id']} | 答: {pred}\n    | 标准: {it['answer']}")
    pg.append((pred, it["answer"]))

res = evaluate(pg)
print("\n=== 결과 ==="); print(json.dumps(res, ensure_ascii=False, indent=2))