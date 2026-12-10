# -*- coding: utf-8 -*-
# chart_to_qwen2vl.py  -  路线④: 从 HuggingFace datasets 直接拉取 ChartQA 并转成
# Qwen2-VL / LlamaFactory 多模态问答格式 (绕开失效的 git 仓库 ibm-aur-nlp)。
#
# 用法 (在 (docs_lm) 环境, 全程 CMD, 不用 PowerShell):
#     python chart_to_qwen2vl.py --inspect                        # 先看真实字段(不写文件)
#     python chart_to_qwen2vl.py --max_samples 800 --jsonl_out ../llama_factory_data/_chart.jsonl
#
# 输出:
#     <out_dir>/chart_train.json   sharegpt(messages) 格式, 可单独直训(可选)
#     <jsonl_out>                  _chart.jsonl, 与 _cord/_self/_para 同一 schema, 供 --merge 合并
#     <out_dir>/images/*.png       图表图片(绝对路径写进 images, merge 会统一拷入 img\)
# 诚实边界: ChartQA 是英文统计图表, 与韩语金融月报不同域, 仅作图表数值/趋势抽取的结构化增强源。
import argparse, json, os, io, sys


def pick_fields(sample):
    from PIL import Image
    img = None
    for k in ('image', 'img', 'pic'):
        v = sample.get(k) if hasattr(sample, 'get') else None
        if v is not None:
            img = v
            break
    if img is None and isinstance(sample, dict):
        for v in sample.values():
            if isinstance(v, Image.Image):
                img = v
                break
    q = None
    for k in ('query', 'question', 'questions'):
        v = sample.get(k) if hasattr(sample, 'get') else None
        if v is None:
            continue
        q = str(v[0]) if isinstance(v, (list, tuple)) and len(v) else str(v)
        break
    a = None
    for k in ('label', 'answer', 'answers', 'answer_text'):
        v = sample.get(k) if hasattr(sample, 'get') else None
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            a = str(v[0]) if len(v) else ''
        else:
            a = str(v)
        break
    return img, q, a


def to_pil(img):
    from PIL import Image
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, (bytes, bytearray)):
        return Image.open(io.BytesIO(img)).convert('RGB')
    if isinstance(img, str) and os.path.exists(img):
        return Image.open(img).convert('RGB')
    return None


def to_short_answer(text):
    # 合并管线铁律: answer 必须是纯片段。ChartQA 的 label 多为数值/Yes-No/短语, 直通;
    # 仅去句末标点。韩语敬语尾截断交给 merge 步骤统一处理。
    s = str(text).strip()
    if not s:
        return s
    return s.rstrip('.。!！?？')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_id', default='ahmed-masry/ChartQA',
                    help='HF 数据集 id, 若该镜像失效可换 ChartQA/ChartQA 等')
    ap.add_argument('--split', default='train', help='使用的 split')
    ap.add_argument('--max_samples', type=int, default=800, help='最多转换多少条')
    ap.add_argument('--out_dir', default='chart_aug', help='图片/单训 json 输出目录')
    ap.add_argument('--dataset_name', default='chart_train',
                    help='在 dataset_info.json 里登记的名字')
    ap.add_argument('--jsonl_out', default='',
                    help='合并用 jsonl 输出路径(如 ../llama_factory_data/_chart.jsonl); 留空则不产出')
    ap.add_argument('--ko_prompt', action='store_true',
                    help='给问题加韩语指令前缀(把英文图表当跨域数值抽取训练)')
    ap.add_argument('--inspect', action='store_true',
                    help='只打印第一条样本的真实结构与可用 split, 不写文件')
    args = ap.parse_args()

    from datasets import load_dataset
    try:
        ds_all = load_dataset(args.dataset_id)
    except Exception as e:
        print('[错误] load_dataset 失败:', e)
        print('      可试: set HF_ENDPOINT=https://hf-mirror.com 后重跑, 或换 --dataset_id')
        sys.exit(1)

    print('=== 可用 split ===')
    print(ds_all)

    if args.inspect:
        split = args.split if args.split in ds_all else list(ds_all.keys())[0]
        s = ds_all[split][0]
        print('')
        print('=== 第一条样本字段 ===')
        for k, v in (s.items() if isinstance(s, dict) else []):
            print('  ' + str(k) + ': ' + type(v).__name__ + ' -> ' + str(v)[:120])
        print('可用 --split 之一: ' + str(list(ds_all.keys())))
        return

    split = args.split if args.split in ds_all else 'train'
    data = ds_all[split]
    img_dir = os.path.join(args.out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)

    records, jsonl_rows, saved = [], [], 0
    n = min(args.max_samples, len(data))
    for i in range(n):
        sample = data[i]
        img, q, a = pick_fields(sample)
        ans = to_short_answer(a)
        if q is None or not str(ans).strip():
            continue
        pil = to_pil(img)
        if pil is None:
            continue
        fn = 'chart_%05d.png' % i
        abs_png = os.path.abspath(os.path.join(img_dir, fn))
        try:
            pil.convert('RGB').save(abs_png)
        except Exception:
            continue
        question = str(q).strip()
        if args.ko_prompt:
            question = '주어진 차트를 보고 질문에 답하세요.\n' + question
        user_val = '<image>\n' + question

        # (a) 单训直用: messages/role 风格 chart_train.json
        records.append({
            'messages': [
                {'role': 'user', 'content': user_val},
                {'role': 'assistant', 'content': str(ans).strip()},
            ],
            'images': [abs_png],
        })
        # (b) 合并管线: conversations/from/value 风格, 与 _cord/_self/_para 同一 schema
        jsonl_rows.append({
            'conversations': [
                {'from': 'human', 'value': user_val},
                {'from': 'gpt', 'value': str(ans).strip()},
            ],
            'images': [abs_png],
        })
        saved += 1

    out_json = os.path.join(args.out_dir, args.dataset_name + '.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print('')
    print('=== 生成完成: %d 条 ===' % saved)
    print('单训 JSON: ' + os.path.abspath(out_json))
    print('图片目录: ' + os.path.abspath(img_dir))

    if args.jsonl_out:
        jpath = os.path.abspath(args.jsonl_out)
        os.makedirs(os.path.dirname(jpath), exist_ok=True)
        with open(jpath, 'w', encoding='utf-8') as f:
            for row in jsonl_rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print('合并 jsonl: ' + jpath + '  (%d 行, 即路线④ _chart)' % len(jsonl_rows))
        print('下一步合并(把你已产出的 _cord/_self/_para 一起列出):')
        print(r'  python convert_to_llamafactory.py --merge "F:\BS\docs_lm_ko\llama_factory_data\_cord.jsonl;F:\BS\docs_lm_ko\llama_factory_data\_self.jsonl;' + jpath + r';F:\BS\docs_lm_ko\llama_factory_data\_para.jsonl" --train ../llama_factory_data\ko_doc_qa_train_aug.json --eval ../llama_factory_data\ko_doc_qa_eval.json --eval_ratio 0.2 --seed 20261105')
    else:
        print('')
        print('--- 粘进 dataset_info.json 的条目 (单训直用) ---')
        info = {args.dataset_name: {
            'file_name': os.path.abspath(out_json),
            'formatting': 'sharegpt',
            'columns': {'messages': 'messages', 'images': 'images'},
            'tags': {'role_tag': 'role', 'content_tag': 'content',
                     'user_tag': 'user', 'assistant_tag': 'assistant'},
        }}
        print(json.dumps(info, ensure_ascii=False, indent=2))
        print('提示: 若走合并管线, 请加 --jsonl_out ../llama_factory_data/_chart.jsonl 重跑')


if __name__ == '__main__':
    main()
