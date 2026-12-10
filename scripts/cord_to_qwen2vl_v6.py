# cord_to_qwen2vl_v6.py
# 拉取 CORD-v2 -> Qwen2-VL sharegpt 问答格式（路线②：数值/字段抽取增强源）
# 关键修复：ground_truth 是 str，必须先 json.loads；结构化内容在 gt["gt_parse"]
# 用法示例:
#   python cord_to_qwen2vl_v6.py --split train --limit 60 --out ..\llama_factory_data\_cord.jsonl
#   python cord_to_qwen2vl_v6.py --split train --limit 60 --out ..\llama_factory_data\_cord.jsonl --debug
import os, json, argparse, random

def _num(s):
    """统一数值串：去千分位逗号、去尾部小数点。'1,346,000'->'1346000', '40,000.'->'40000', '-45'->'-45'"""
    if s is None:
        return None
    return str(s).strip().replace(",", "").rstrip(".")

def extract_qa(gt, lang="ko", rng=None):
    """从单条 ground_truth(已 loads 的 dict) 抽数值/字段问答。返回 [(question, answer), ...]"""
    rng = rng or random
    gp = gt.get("gt_parse")
    if not isinstance(gp, dict):
        return []
    out = []
    total = (gp.get("total") or {}).get("total_price")
    sub = gp.get("sub_total") or {}
    menu = gp.get("menu") or []

    if total:
        out.append(("이 영수증의 총 결제 금액은 얼마인가요?", _num(total)))
    if sub.get("subtotal_price"):
        out.append(("소계(subtotal) 금액은 얼마인가요?", _num(sub.get("subtotal_price"))))
    if sub.get("tax_price"):
        out.append(("세금(tax) 금액은 얼마인가요?", _num(sub.get("tax_price"))))
    if sub.get("service_price"):
        out.append(("서비스 요금은 얼마인가요?", _num(sub.get("service_price"))))

    def pv(it):
        try:
            return float(_num(it.get("price")) or 0)
        except Exception:
            return 0.0

    if menu:
        out.append(("영수증에 주문한 메뉴 항목은 총 몇 개인가요?", str(len(menu))))
        # 最贵项（名称 + 价格）
        valid = [m for m in menu if str(m.get("nm", "")).strip()]
        if valid:
            mx = max(valid, key=pv)
            nm = str(mx["nm"]).strip()
            out.append(("가장 비싼 메뉴는 무엇인가요?", nm))
            if mx.get("price") is not None:
                out.append(("가장 비싼 메뉴의 가격은 얼마인가요?", _num(mx.get("price"))))
            # 随机抽 1~2 个具体项价格
            for it in rng.sample(valid, k=min(2, len(valid))):
                nm = str(it["nm"]).strip()
                if it.get("price") is not None:
                    out.append(("메뉴 '%s'의 가격은 얼마인가요?" % nm, _num(it.get("price"))))

    # 过滤空答
    return [(q, str(a)) for q, a in out if a not in (None, "")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="naver-clova-ix/cord-v2")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-dir", default="../llama_factory_data/images_cord")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.repo, split=args.split)
    print(f"[INFO] {args.split} 总条数 = {len(ds)} | 列 = {ds.column_names}")

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    os.makedirs(args.img_dir, exist_ok=True)

    n_img = n_sample = n_skip = 0
    dumped = False
    with open(args.out, "w", encoding="utf-8") as fw:
        for i, s in enumerate(ds):
            if n_sample >= args.limit:
                break
            try:
                gt_raw = s["ground_truth"]
                gt = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw

                if args.debug and not dumped:
                    gp = gt.get("gt_parse") if isinstance(gt, dict) else None
                    print("[DEBUG] gt keys =", list(gt.keys()) if isinstance(gt, dict) else type(gt))
                    print("[DEBUG] gt_parse keys =", list(gp.keys()) if isinstance(gp, dict) else gp)
                    dumped = True

                qa = extract_qa(gt, lang=args.lang, rng=rng)
                if not qa:
                    n_skip += 1
                    continue

                # 存图片
                img = s["image"]
                img_name = f"{args.split}_{i}.png"
                img_path = os.path.join(args.img_dir, img_name)
                try:
                    img.convert("RGB").save(img_path)
                except Exception:
                    img.save(img_path)
                n_img += 1

                # 同一张图的多条问答各自成一条样本（sharegpt 单轮）
                for q, a in qa:
                    rec = {
                        "messages": [
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": a},
                        ],
                        "images": [img_path.replace("\\", "/")],
                    }
                    fw.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_sample += 1
            except Exception as e:
                if args.debug:
                    print(f"[ERR] idx={i}: {type(e).__name__}: {e}")
                n_skip += 1
                continue

    print(f"[OK] 图片 {n_img} 张 -> {args.img_dir}")
    print(f"[OK] 样本 {n_sample} 条 -> {args.out}  (跳过 {n_skip} 条)")
    print("\n粘进 llama_factory_data/dataset_info.json 的条目:")
    print(json.dumps({
        "cord": {
            "file_name": os.path.basename(args.out),
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"}
        }
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
