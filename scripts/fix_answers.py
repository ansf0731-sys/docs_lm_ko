
import json
import shutil
from pathlib import Path

p = Path(r"F:\BS\docs_lm_ko\llama_factory_data\train.jsonl")
backup = p.with_suffix(".jsonl.pre_answer_fix.bak")

shutil.copy2(p, backup)

rows = [
    json.loads(line)
    for line in p.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

fixed = 0

for row in rows:
    for message in row.get("messages", []):
        if message.get("role") != "assistant":
            continue

        content = message.get("content")

        if isinstance(content, list):
            message["content"] = "".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
            fixed += 1

p.write_text(
    "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in rows
    ),
    encoding="utf-8"
)

print("答案格式修复完成")
print("样本数:", len(rows))
print("修复的答案数:", fixed)
print("修复前备份:", backup)
