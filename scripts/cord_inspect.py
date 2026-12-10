# cord_inspect.py  —— 只看真实结构，不写文件
import json
from datasets import load_dataset

ds = load_dataset("naver-clova-ix/cord-v2", split="train")
print("总条数 =", len(ds))

s = ds[0]
print("顶层类型 =", type(s))
print("顶层 keys =", list(s.keys()))

# image
img = s["image"]
print("image 类型 =", type(img), "| mode/size =", getattr(img, "mode", None), getattr(img, "size", None))

# ground_truth
gt_raw = s["ground_truth"]
print("ground_truth 类型 =", type(gt_raw))

if isinstance(gt_raw, str):
    gt = json.loads(gt_raw)      # 关键：先反序列化
else:
    gt = gt_raw

print("gt 解析后类型 =", type(gt), "| gt keys =", list(gt.keys()) if isinstance(gt, dict) else "N/A")
print("----- ground_truth JSON 前 3000 字 -----")
print(json.dumps(gt, ensure_ascii=False, indent=2)[:3000])