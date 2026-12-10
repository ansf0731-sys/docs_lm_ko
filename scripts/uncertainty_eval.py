# -*- coding: utf-8 -*-
# =====================================================================
#  不确定性评估模块 (ECE / AUROC)  —  毕业设计  不确定性评估  [字段自适应版 v3]
#  作用: 复用 merged 权重 + eval_metrics.evaluate, 给每题算 token 熵/序列置信度,
#        汇总 ECE 与 AUROC, 证明模型能否认出自己不知道的答案。
#  v3 修复(本轮): eval 文件是 LlamaFactory 的 ShareGPT 格式 ——
#        每条 = {"conversations":[{"from":"human","value":...},{"from":"gpt","value":...}], "images":[...]}
#        v2 只认 question/instruction/messages, 所以整份全部 SKIP。v3 增加 conversations 解析。
#  运行(在 scripts 目录, 全程 CMD, 不要 PowerShell):
#    python uncertainty_eval.py --merged F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4 ^
#        --qa ..\llama_factory_data\ko_doc_qa_eval.json ^
#        --pages F:\BS\docs_lm_ko\outputs\pages --limit 40
#  产物: uncertainty_per_item.csv / uncertainty_summary.json /
#        uncertainty_reliability.png / uncertainty_auroc.png
# =====================================================================
import argparse, os, time, json, math, csv, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

try:
    from eval_metrics import evaluate
    print('[INFO] 已加载 eval_metrics.evaluate 做对/错判定')
except Exception as e:
    print('[WARN] 未找到 eval_metrics, 使用内置简化判定:', e)
    import difflib
    def evaluate(pairs):
        def norm(s): return re.sub(r'[\s,.%만억]', '', str(s)).lower()
        em = sum(int(norm(p) == norm(g[0])) for p, g in pairs) / max(len(pairs), 1)
        anls = sum(max(difflib.SequenceMatcher(None, norm(p), norm(gg)).ratio()
                       for gg in g) for p, g in pairs) / max(len(pairs), 1)
        match = sum(int(any(norm(gg) in norm(p) for gg in g))
                    for p, g in pairs) / max(len(pairs), 1)
        return {'EM': round(em, 4), 'ANLS': round(anls, 4), 'Match': round(match, 4)}

INSTR = '질문에 대해 답(수치·단어·년도 등 핵심만)만 출력하세요. 설명·문장 금지. 질문: '

# ---------------- 字段自适应取数 ----------------
Q_KEYS = ['question', 'instruction', 'prompt', 'query', 'input', 'q', 'text']
A_KEYS = ['answer', 'answers', 'output', 'outputs', 'response', 'responses', 'label', 'gold', 'a']
P_KEYS = ['page', 'images', 'image', 'img', 'file', 'filename', 'image_path']

def _as_list(x):
    if x is None: return []
    if isinstance(x, list): return x
    return [x]

def _clean(s):
    # 去掉 ShareGPT / Qwen 模板里的 <image> <video> 占位符与多余空白
    if not isinstance(s, str): return ''
    s = re.sub(r'<\|[^|]*\|>', '', s)
    s = re.sub(r'<(image|video)>', '', s, flags=re.I)
    return s.strip()

def _from_messages(item):
    q = None; a = None
    for m in item.get('messages', []):
        role = m.get('role'); c = m.get('content')
        if isinstance(c, list):
            txt = ' '.join(seg.get('text', '') for seg in c
                           if isinstance(seg, dict) and seg.get('type') == 'text')
        else:
            txt = c if isinstance(c, str) else ''
        if role in ('user', 'human') and txt and q is None: q = txt
        if role in ('assistant', 'gpt') and txt and a is None: a = txt
    return q, a

def _from_conversations(item):
    # LlamaFactory ShareGPT: conversations=[{from:human,value:...},{from:gpt,value:...}]
    q = None; a = None
    for m in item.get('conversations', []):
        role = (m.get('from') or m.get('role') or '').lower()
        val = _clean(m.get('value') or m.get('content'))
        if role in ('human', 'user') and val and q is None: q = val
        if role in ('gpt', 'assistant') and val and a is None: a = val
    return q, a

def pick(d, keys):
    for k in keys:
        if k in d and d[k] not in (None, '', []):
            return d[k]
    return None

def extract_qa(item):
    q = pick(item, Q_KEYS); a = pick(item, A_KEYS)
    if q is None or a is None:
        mq, ma = _from_messages(item)
        q = q if q is not None else mq
        a = a if a is not None else ma
    if q is None or a is None:                       # v3 新增: ShareGPT conversations
        cq, ca = _from_conversations(item)
        q = q if q is not None else cq
        a = a if a is not None else ca
    if isinstance(q, str): q = _clean(q)
    img = pick(item, P_KEYS)
    if isinstance(img, list):
        img = img[0] if img else None
    ans = [_clean(x) if isinstance(x, str) else str(x) for x in _as_list(a)]
    ans = [x for x in ans if x not in (None, '')]
    q = '' if q is None else str(q).strip()
    return q, ans, (str(img) if img else None)

def resolve_image(page, pages_dir, base_dirs):
    # 图可能是绝对路径、相对 qa 的路径、或纯文件名(在 pages 目录)
    if not page: return None
    if os.path.isabs(page) and os.path.exists(page): return page
    bn = os.path.basename(page)
    cands = [os.path.join(pages_dir, bn)]
    cands += [os.path.join(d, page) for d in base_dirs]
    cands += [os.path.join(d, bn) for d in base_dirs]
    for c in cands:
        if os.path.exists(c): return c
    return None

def correct_flag(res):
    if not res: return 0
    em = res.get('EM', 0.0)
    match = res.get('Match(수치/포함)', res.get('Match', 0.0))
    return 1 if (em >= 0.5 or match >= 0.5) else 0

def gen_with_uncertainty(model, processor, img, q, max_new_tokens=64):
    prompt = q if q.startswith('질문에') else (INSTR + q)
    msgs = [{'role': 'user', 'content': [
        {'type': 'image', 'image': img},
        {'type': 'text', 'text': prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(msgs)
    inputs = processor(text=[text], images=images, padding=True, return_tensors='pt').to('cuda')
    in_len = inputs.input_ids.shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         output_scores=True, return_dict_in_generate=True, do_sample=False)
    seq = out.sequences[0]; new_ids = seq[in_len:]
    step_logp, step_entropy = [], []
    for t, logits in enumerate(out.scores):
        lg = logits[0].float()
        logp = torch.log_softmax(lg, dim=-1); p = logp.exp()
        step_entropy.append(-(p * logp).sum().item())
        if t < new_ids.shape[0]:
            step_logp.append(logp[new_ids[t]].item())
    pred = processor.decode(new_ids, skip_special_tokens=True).strip()
    mean_entropy = float(np.mean(step_entropy)) if step_entropy else 0.0
    mean_logprob = float(np.mean(step_logp)) if step_logp else 0.0
    confidence = math.exp(mean_logprob)
    return pred, mean_entropy, mean_logprob, confidence

def compute_ece(confidence, correct, bins=10):
    conf = np.array(confidence, float); acc = np.array(correct, float)
    edges = np.linspace(0, 1, bins + 1); ece, parts = 0.0, []
    for i in range(bins):
        m = (conf >= edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0: continue
        acc_b, conf_b, n_b = acc[m].mean(), conf[m].mean(), m.sum()
        ece += n_b / len(conf) * abs(acc_b - conf_b)
        parts.append((edges[i], edges[i + 1], int(n_b), acc_b, conf_b))
    return ece, parts

def compute_auroc(uncertainty, correct):
    score = np.array(uncertainty, float); label = np.array(correct, int)
    pos, neg = (label == 0).sum(), (label == 1).sum()
    if pos == 0 or neg == 0: return float('nan'), int(pos), int(neg)
    order = np.argsort(score, kind='mergesort')
    ranks = np.empty(len(score), float); ranks[order] = np.arange(1, len(score) + 1)
    s_sorted = score[order]; i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]: j += 1
        if j > i: ranks[order[i:j + 1]] = np.mean(np.arange(i + 1, j + 2))
        i = j + 1
    auc = (ranks[label == 0].sum() - pos * (pos + 1) / 2) / (pos * neg)
    return float(auc), int(pos), int(neg)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--merged', default=r'F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4')
    ap.add_argument('--qa', default=r'..\llama_factory_data\ko_doc_qa_eval.json')
    ap.add_argument('--pages', default=r'F:\BS\docs_lm_ko\outputs\pages')
    ap.add_argument('--outdir', default='uncertainty')
    ap.add_argument('--max_tok', type=int, default=64)
    ap.add_argument('--limit', type=int, default=0, help='只评估前 N 条(0=全部); 快速验证建议 40')
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)

    print('[CHECK] MERGED == ' + a.merged)
    sfs = [f for f in os.listdir(a.merged) if f.endswith('.safetensors')]
    assert sfs, '[FATAL] merged 目录里没有 safetensors, 先 export 再评估'
    sf = os.path.join(a.merged, sorted(sfs)[0])
    print('[CHECK] 权重文件 = ' + sf)
    print('[CHECK] 修改时间 = ' + time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(sf))))
    print('[CHECK] 大小(GB) = ' + str(round(os.path.getsize(sf) / 1e9, 3)))

    processor = AutoProcessor.from_pretrained(a.merged)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        a.merged, torch_dtype=torch.bfloat16, device_map='auto')

    qa = json.load(open(a.qa, encoding='utf-8'))
    if isinstance(qa, dict): qa = qa.get('data', list(qa.values()))
    if qa:
        print('[CHECK] eval 条数 = %d | 首条字段 = %s' % (len(qa), list(qa[0].keys())))
    # 图片可能落在这几个目录里(相对路径解析用)
    qa_dir = os.path.dirname(os.path.abspath(a.qa))
    base_dirs = [qa_dir, os.path.join(qa_dir, 'images'), os.getcwd(), a.pages]
    if a.limit and a.limit > 0: qa = qa[:a.limit]
    print('[CHECK] 本次待评条数 = %d (limit=%d)' % (len(qa), a.limit))

    rows = []; miss = 0; miss_noimg = 0
    for it in qa:
        q, ans, page = extract_qa(it)
        if not q or not ans:
            miss += 1
            print('[SKIP] 取不到 question/answer, 字段=%s' % list(it.keys())); continue
        img = resolve_image(page, a.pages, base_dirs)
        if img is None:
            miss_noimg += 1
            print('[SKIP] 缺图: %s | Q=%s' % (page, q[:24])); continue
        pred, ent, mlp, conf = gen_with_uncertainty(model, processor, img, q, a.max_tok)
        res = evaluate([(pred, ans)])
        flag = correct_flag(res)
        rows.append({'id': it.get('id', len(rows) + 1), 'pred': pred,
                     'gold': '|'.join(ans)[:60], 'correct': flag,
                     'entropy': round(ent, 5), 'mean_logprob': round(mlp, 5),
                     'confidence': round(conf, 5)})
        print('Q%s | %s | 熵=%.4f 置信=%.3f | %s' % (
            it.get('id', '?'), 'OK ' if flag else 'ERR', ent, conf, pred[:40]))

    if not rows:
        raise SystemExit('[FATAL] 没有任何可评估条目(缺问答=%d, 缺图=%d)。把上面打印的首条字段与一条 SKIP 提示贴回来。' % (miss, miss_noimg))

    csv_path = os.path.join(a.outdir, 'uncertainty_per_item.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    conf = [r['confidence'] for r in rows]; ent = [r['entropy'] for r in rows]; cor = [r['correct'] for r in rows]
    ece, parts = compute_ece(conf, cor)
    auc, n_pos, n_neg = compute_auroc(ent, cor)
    acc = float(np.mean(cor)) if cor else 0.0
    ent_ok = float(np.mean([e for e, c in zip(ent, cor) if c == 1])) if any(c == 1 for c in cor) else float('nan')
    ent_err = float(np.mean([e for e, c in zip(ent, cor) if c == 0])) if any(c == 0 for c in cor) else float('nan')
    summary = {'n_items': len(rows), 'n_skipped': miss, 'n_skipped_no_image': miss_noimg,
        'accuracy_EM_or_Match': round(acc, 4), 'ECE': round(ece, 4),
        'AUROC': (round(auc, 4) if auc == auc else None),
        'AUROC_note': '正类=答错, 分数=token熵; 越接近1说明熵越能识别错答; 0.5=无区分力',
        'n_wrong': n_pos, 'n_correct': n_neg,
        'entropy_mean_correct': (round(ent_ok, 5) if ent_ok == ent_ok else None),
        'entropy_mean_wrong': (round(ent_err, 5) if ent_err == ent_err else None)}
    json.dump(summary, open(os.path.join(a.outdir, 'uncertainty_summary.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    print('\n=== 不확실성 요약 ==='); print(json.dumps(summary, ensure_ascii=False, indent=2))

    if parts:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], 'k--', lw=1, label='perfect calibration')
        centers = [(p[0] + p[1]) / 2 for p in parts]
        accs = [p[3] for p in parts]; confs = [p[4] for p in parts]
        ax.bar(centers, accs, width=0.09, alpha=0.5, color='#4C8BF5', label='accuracy')
        ax.plot(confs, accs, 'o-', color='#E8710A', lw=0.8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel('confidence (mean token prob)'); ax.set_ylabel('accuracy')
        ax.set_title('ECE = %.3f' % ece); ax.legend(); ax.grid(True, alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(a.outdir, 'uncertainty_reliability.png'), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    e_ok = [e for e, c in zip(ent, cor) if c == 1]; e_err = [e for e, c in zip(ent, cor) if c == 0]
    data = [x for x in (e_ok, e_err) if x]
    labels = [t for t, x in zip(['correct', 'wrong'], (e_ok, e_err)) if x]
    if data:
        try: ax.boxplot(data, tick_labels=labels)
        except TypeError: ax.boxplot(data, labels=labels)
    ax.set_ylabel('mean token entropy (uncertainty)')
    ax.set_title(('AUROC = %.3f' % auc) if auc == auc else 'AUROC = N/A')
    ax.grid(True, alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(a.outdir, 'uncertainty_auroc.png'), dpi=120); plt.close(fig)
    print('[OK] 产物写入 %s : CSV / summary.json / reliability.png / auroc.png' % a.outdir)

if __name__ == '__main__':
    main()
