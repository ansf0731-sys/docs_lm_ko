import json, os

BASE = r"F:\BS\docs_lm_ko\outputs\evidence\full_eval_baseline.json"
PAGE_DIR = r"F:\BS\docs_lm_ko\outputs\pages"
TPL = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa_label.json"

det = json.load(open(BASE, encoding="utf-8"))["details"]
tpl = []
print("=== 逐条看图核对（打开 image_path 指向的图，把 correct_answer 填成图里【真实】值）===")
for it in det:
    img = os.path.join(PAGE_DIR, it["page"])
    print(f"\n[Q{it['id']}] 图: {img}")
    print(f"   问: {it['question']}")
    print(f"   旧标答(错): {it['answer']}")
    print(f"   模型读出(参考,可能有误): {it['prediction'][:60]}")
    tpl.append({
        "id": it["id"],
        "page": it["page"],
        "question": it["question"],
        "old_answer": it["answer"],
        "model_read": it["prediction"],
        "correct_answer": []   # ← 看图后在这里填真实值（字符串列表）
    })
json.dump(tpl, open(TPL, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n模板已存: {TPL}")
print("打开它，对照每张图把 correct_answer 填成图里真实值，填完回我。")