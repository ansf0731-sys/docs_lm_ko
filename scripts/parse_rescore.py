from datasets import load_dataset
import json, os

ds = load_dataset("naver-clovaai/cord-v2")  # 若报错改用 naver-clova-ix/cord-v2
out_dir = "F:/BS/docs_lm_ko/data_raw/cord_v2_qa"
os.makedirs(out_dir + "/images", exist_ok=True)

TARGETS = {
    "total.price": "이 영수증의 총 금액(total price)은 얼마인가요?",
    "date": "이 영수증의 발급 날짜(date)는 언제인가요?",
    "menu.item": "주문한 메뉴(menu)는 무엇인가요?",
}

rows = []
for i, ex in enumerate(ds["train"]):
    if i >= 80: break                       # 先取 80 张够做 few-shot/扩充
    img = ex["image"]
    img_name = f"cord_{i:04d}.jpg"
    img.convert("RGB").save(f"{out_dir}/images/{img_name}")

    parse_seq = ex["ground_truth"]["info"]["parse_seq"]  # v2 多了 info 这层
    for it in parse_seq:
        cat = it.get("category")
        if cat in TARGETS:
            rows.append({"id": f"cord_{i}_{cat}",
                         "image": f"images/{img_name}",
                         "question": TARGETS[cat],
                         "answer": it.get("text", "")})

with open(f"{out_dir}/cord_v2_qa.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("生成", len(rows), "条")