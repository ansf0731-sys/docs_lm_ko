import os, shutil

SRC_DIRS = [
    r"F:\BS\docs_lm_ko\scripts\chart_aug\images",
    r"F:\BS\docs_lm_ko\llama_factory_data\images_cord",
]
DST = r"F:\BS\docs_lm_ko\outputs\pages"

os.makedirs(DST, exist_ok=True)
copied, skipped, conflict = 0, 0, []

for src in SRC_DIRS:
    if not os.path.isdir(src):
        print("目录不存在:", src); continue
    for f in os.listdir(src):
        if not f.lower().endswith(".png"):
            continue
        s = os.path.join(src, f)
        d = os.path.join(DST, f)
        if os.path.exists(d):
            # 同名但大小不同 -> 记为冲突，需人工看
            if os.path.getsize(d) != os.path.getsize(s):
                conflict.append(f)
            skipped += 1
            continue
        shutil.copy2(s, d)
        copied += 1

print("拷贝完成: 新增", copied, "已存在", skipped)
if conflict:
    print("⚠️ 同名不同内容(需人工核对):", conflict[:20])

total = sum(1 for _, _, fs in os.walk(DST) for f in fs if f.lower().endswith(".png"))
print("pages 现有 png 总数 =", total)