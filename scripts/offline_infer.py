# -*- coding: utf-8 -*-
# offline_infer.py  修复版: 稳健图片路径解析
# - 复用 eval_metrics.evaluate 做对/错判定
# - Run A 默认 Prompt / Run B 强制简答 Prompt 的 EM/ANLS A/B 对照
# - 真正找不到图片 => 跳过该题(不计 0 分), 在 summary 报告 n_skipped_no_image
# 用法(全程 CMD):
#   python offline_infer.py --merged F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4 --qa ..\llama_factory_data\ko_doc_qa_eval.json --pages F:\BS\docs_lm_ko\outputs\pages --limit 40
#   可选 --root F:\BS\docs_lm_ko
import os, sys, json, glob, argparse, importlib.util, datetime

ap = argparse.ArgumentParser()
ap.add_argument('--merged', required=True)
ap.add_argument('--qa', required=True)
ap.add_argument('--pages', default='')
ap.add_argument('--root', default='')
ap.add_argument('--limit', type=int, default=40)
ap.add_argument('--out', default='')
args = ap.parse_args()

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(args.root) if args.root else os.path.abspath(os.path.join(HERE, '..'))
QA_DIR = os.path.dirname(os.path.abspath(args.qa))
PAGES = os.path.abspath(args.pages) if args.pages else ''
OUT = os.path.abspath(args.out) if args.out else os.path.join(ROOT, 'outputs', 'offline_validation')
os.makedirs(OUT, exist_ok=True)

def _load_eval_metrics():
    for cand in [os.path.join(HERE, 'eval_metrics.py'), os.path.join(ROOT, 'scripts', 'eval_metrics.py')]:
        if os.path.exists(cand):
            spec = importlib.util.spec_from_file_location('eval_metrics', cand)
            m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
    return None
_emod = _load_eval_metrics()
print('[INFO] ' + ('loaded eval_metrics.evaluate' if _emod else 'eval_metrics not found, use builtin loose match'))

def _match(pred, gold):
    pred = str(pred).strip().lower(); gold = str(gold).strip().lower()
    if not gold:
        return 0
    return 1 if (gold in pred or pred in gold) else 0

def resolve_image(raw):
    cands = []; base = ''
    if raw:
        cands += [raw, os.path.join(ROOT, raw), os.path.join(HERE, raw), os.path.join(QA_DIR, raw)]
        base = os.path.basename(raw)
        if PAGES:
            cands.append(os.path.join(PAGES, base))
        cands.append(os.path.join(ROOT, base))
    for c in cands:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    if base:
        for sroot in [PAGES, os.path.join(ROOT, 'data'), os.path.join(ROOT, 'outputs'), ROOT]:
            if sroot and os.path.isdir(sroot):
                hit = glob.glob(os.path.join(sroot, '**', base), recursive=True)
                if hit:
                    return os.path.abspath(hit[0])
    return None

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
import torch
try:
    from qwen_vl_utils import process_vision_info
except Exception as _e:
    print('[WARN] qwen_vl_utils not installed:', _e); process_vision_info = None

print('[INFO] Loading model from ' + args.merged + ' ...')
model = Qwen2VLForConditionalGeneration.from_pretrained(args.merged, torch_dtype='bfloat16', device_map='auto')
processor = AutoProcessor.from_pretrained(args.merged)
model.eval()

w = glob.glob(os.path.join(args.merged, '*.safetensors'))
if w:
    mt = datetime.datetime.fromtimestamp(os.path.getmtime(w[0]))
    print('[CHECK] MERGED == ' + os.path.abspath(args.merged))
    print('[CHECK] 权重文件 = ' + w[0])
    print('[CHECK] 修改时间 = ' + mt.strftime('%Y-%m-%d %H:%M:%S'))
    print('[CHECK] 大小(GB) = %.3f' % (os.path.getsize(w[0]) / 1024 ** 3))

data = json.load(open(args.qa, encoding='utf-8'))
if args.limit:
    data = data[:args.limit]
print('[CHECK] 待评条数 = %d (limit=%d)' % (len(data), args.limit))
if data:
    sample = data[0].get('images', data[0].get('image', ''))
    print('[CHECK] 首条 images 示例 = ' + json.dumps(sample, ensure_ascii=False)[:240])

PROMPT_B = '답변은 문제의 정답만 간결하게(단답)만 출력하세요. 설명과 문장 금지.'

def extract_conv(item):
    conv = item.get('conversations', []); q, a = '', ''
    for t in conv:
        role = (t.get('from') or t.get('role') or '').lower()
        val = t.get('value') or t.get('content') or ''
        if role in ('human', 'user', 'q') and not q:
            q = val
        elif role in ('gpt', 'assistant', 'a') and not a:
            a = val
    return q, a

def gen(prompt_text, img_path, concise=False):
    content = []
    if img_path:
        content.append({'type': 'image', 'image': img_path})
    content.append({'type': 'text', 'text': prompt_text})
    msgs = []
    if concise:
        msgs.append({'role': 'system', 'content': PROMPT_B})
    msgs.append({'role': 'user', 'content': content})
    try:
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if process_vision_info:
            image_inputs, video_inputs = process_vision_info(msgs)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors='pt').to(model.device)
        else:
            from PIL import Image
            img = Image.open(img_path).convert('RGB')
            inputs = processor(text=[text], images=[img], padding=True, return_tensors='pt').to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
    except Exception as e:
        return '<<ERR:' + str(e)[:60] + '>>'

def run(mode_concise):
    n_ok = 0; n_skip = 0; sum_em = 0.0; sum_anls = 0.0; per = []
    for idx, item in enumerate(data):
        raw = item.get('images') or item.get('image') or ''
        if isinstance(raw, list):
            raw = raw[0] if raw else ''
        img = resolve_image(raw)
        if img is None:
            n_skip += 1; print('[SKIP] item %d raw=%r' % (idx, raw)); continue
        q, gold = extract_conv(item)
        gold_list = gold if isinstance(gold, list) else [gold]
        pred = gen(q, img, concise=mode_concise)
        em = anls = 0.0; correct = False
        if _emod:
            try:
                r = _emod.evaluate(pred, gold_list)
                em = r.get('EM', r.get('em', 0)); anls = r.get('ANLS', r.get('anls', 0)); correct = (em > 0) or (anls > 0.5)
            except Exception:
                em = anls = float(_match(pred, gold_list[0])); correct = em > 0
        else:
            em = anls = float(_match(pred, gold_list[0])); correct = em > 0
        sum_em += em; sum_anls += anls; n_ok += (1 if correct else 0)
        per.append({'idx': idx, 'gold': str(gold_list), 'pred': pred, 'em': round(float(em), 4), 'anls': round(float(anls), 4), 'correct': int(correct)})
    denom = max(1, len(data) - n_skip)
    return {'avg_em': round(sum_em / denom, 4), 'avg_anls': round(sum_anls / denom, 4), 'n_correct': n_ok, 'n_valid': len(data) - n_skip, 'n_skipped_no_image': n_skip}, per

print('=== Run A: Default Prompt ===')
resA, perA = run(False)
print('=== Run B: Concise Prompt ===')
resB, perB = run(True)

summary = {'limit': args.limit, 'note': 'n_valid must >0 to be valid; if n_skipped_no_image large, paste the first images sample back', 'default_prompt': resA, 'concise_prompt': resB}
fails = [p for p in perA if p['correct'] == 0]
import csv
with open(os.path.join(OUT, 'offline_failures.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.DictWriter(f, fieldnames=['idx', 'gold', 'pred', 'em', 'anls', 'correct'], extrasaction='ignore'); wtr.writeheader()
    for r in fails:
        wtr.writerow(r)
with open(os.path.join(OUT, 'offline_per_item.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    wtr = csv.DictWriter(f, fieldnames=['idx', 'gold', 'pred', 'em', 'anls', 'correct'], extrasaction='ignore'); wtr.writeheader()
    for r in perA:
        wtr.writerow(r)
json.dump(summary, open(os.path.join(OUT, 'offline_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('[OK] Summary -> ' + os.path.join(OUT, 'offline_summary.json'))
print('[OK] Failures -> ' + os.path.join(OUT, 'offline_failures.csv') + ' (%d items)' % len(fails))
print(json.dumps(summary, ensure_ascii=False, indent=2))
