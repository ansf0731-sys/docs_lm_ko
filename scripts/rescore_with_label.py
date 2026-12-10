import json, re, os, unicodedata
from Levenshtein import ratio as lev

LABEL = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa_label.json"
BASE  = r"F:\BS\docs_lm_ko\outputs\evidence\full_eval_baseline.json"
OUT   = r"F:\BS\docs_lm_ko\outputs\evidence\rescore_checked.json"

def norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"[^\w\s]", "", s).lower()
    return re.sub(r"\s+", "", s)

label = json.load(open(LABEL, encoding="utf-8"))
base  = {it["id"]: it for it in json.load(open(BASE, encoding="utf-8"))["details"]}

n = 0; em = anls = 0.0
checked = []
print("=== 只对【已填 correct_answer】的题打分（未填的自动跳过）===")
for it in label:
    ca = it.get("correct_answer", [])
    if not ca:
        print(f"[跳过 Q{it['id']}] correct_answer 未填")
        continue
    pred = base[it["id"]]["prediction"]
    pn = norm(pred)
    e = 1.0 if any(pn == norm(g) for g in ca) else 0.0
    a = 0.0
    for g in ca:
        s = lev(pn, norm(g))
        if s >= 0.5:
            a = max(a, s)
    em += e; anls += a; n += 1
    print(f"[Q{it['id']}] 标答:{ca} | 预测:{pred[:40]} | EM={e} ANLS={a:.2f}")
    checked.append({"id": it["id"], "answer": ca, "prediction": pred,
                    "EM": e, "ANLS": round(a, 4)})

if n:
    print("\n=== 已核对题真实指标（共 %d 题）===" % n)
    print(f"EM={em/n:.4f}  ANLS={anls/n:.4f}")
    json.dump({"checked_count": n, "EM": round(em/n,4), "ANLS": round(anls/n,4),
               "details": checked}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("已存:", OUT)
else:
    print("correct_answer 还全空。先去 page1.png 核对填标题/年份/机构 3 条！")