
import json
import shutil
from pathlib import Path

p = Path(r"F:\BS\docs_lm_ko\llama_factory_data\train.jsonl")
backup = p.with_suffix(".jsonl.bak")

if not backup.exists():
    shutil.copy2(p, backup)

rows = [
    json.loads(line)
    for line in p.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

fixed_images = 0

for row in rows:
    for message in row.get("messages", []):
        if message.get("role") != "user":
            continue

        content = message.get("content")

        if not isinstance(content, list):
            continue

        image_count = sum(
            1 for item in content
            if item.get("type") == "image"
        )

        text = "".join(
            item.get("text", "")
            for item in content
            if item.get("type") == "text"
        )

        if image_count:
            message["content"] = (
                " ".join(["<image>"] * image_count + [text])
            ).strip()
            fixed_images += image_count

p.write_text(
    "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in rows
    ),
    encoding="utf-8"
)

print("修复完成")
print("样本数:", len(rows))
print("插入图片占位符:", fixed_images)
print("备份文件:", backup)
