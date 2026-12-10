# -*- coding: utf-8 -*-
# k-shot few-shot 评测 + zero-shot 对照（不重训）。
# v3 修复：上一版只对 support 训练池做了图片存在性过滤，漏了对 --qa 评测条目图片的校验，
#          导致 eval 里引用了却没导出到 pages 的图（如 train_1.png）一塞进模型就 FileNotFoundError。
#          本版：递归建 pages 索引 + 用 PIL 真验每张图；eval 图缺失该题计0并跳过，不再崩。
# 用法:
#   python fewshot_eval_patch.py --merged F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4 --k 0,2,4 --qa F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_eval.json --pages F:\BS\docs_lm_ko\outputs\pages
import argparse, os, time, json, torch, random
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image

try:
    from eval_metrics import evaluate          # 你现有的归一化/EM/ANLS/Match
except Exception:
    def evaluate(pairs):
        import re, difflib
        def norm(s): return re.sub(r"[\s,.%만억]","",str(s)).lower()
        em=sum(int(norm(p)==norm(g[0])) for p,g in pairs)/max(len(pairs),1)
        anls=sum(max(difflib.SequenceMatcher(None,norm(p),norm(gg)).ratio() for gg in g) for p,g in pairs)/max(len(pairs),1)
        match=sum(int(any(norm(gg) in norm(p) for gg in g)) for p,g in pairs)/max(len(pairs),1)
        return {"EM":round(em,4),"ANLS":round(anls,4),"Match":round(match,4)}

TRAIN_FILE = r"F:\BS\docs_lm_ko\llama_factory_data\ko_doc_qa_train_aug.json"
INSTR = "질문에 대해 답(수치·단어·년도 등 핵심만)만 출력하세요. 설명·문장 금지. 질문: "

def load(path):
    return json.load(open(path,encoding="utf-8"))

def build_pages_index(pages_dir):
    """递归扫 pages 目录树，建 basename -> 绝对路径 的索引（应对图在子目录/相对路径写法不一）。"""
    idx = {}
    for root, _, files in os.walk(pages_dir):
        for fn in files:
            if fn.lower().endswith((".png",".jpg",".jpeg",".bmp",".webp")):
                idx.setdefault(fn, os.path.join(root, fn))
    return idx

def check_img(index, pages_dir, img_rel):
    """把 img_rel 解析成一个真正能被 PIL 打开的绝对路径；失败返回 None。"""
    if not img_rel:
        return None
    base = img_rel.replace("\\","/").split("/")[-1]
    cand = index.get(base) or os.path.join(pages_dir, base)
    if not os.path.isfile(cand):
        return None
    try:
        with Image.open(cand) as im:
            im.verify()
        return cand
    except Exception:
        return None

def _first(conv, want_user):
    for c in conv:
        role = str(c.get("from", c.get("role", ""))).lower()
        val  = c.get("value", c.get("content", ""))
        is_user = role in ("human","user")
        if want_user and is_user:
            return val
        if (not want_user) and (not is_user) and role in ("gpt","assistant","bot"):
            return val
    return ""

def parse_item(d):
    """返回 (question, answer, image_rel)。兼容 sharegpt/messages/纯问答 三种结构，缺项返回空串。"""
    conv = d.get("conversations") or d.get("messages")
    if conv:
        q = _first(conv, True); a = _first(conv, False)
    else:
        q = d.get("question",""); a = d.get("answer","")
    if isinstance(a, list):
        a = a[0] if a else ""
    imgs = d.get("images") or []
    if not imgs and d.get("page"):
        imgs = [d["page"]]
    img_rel = imgs[0] if imgs else ""
    return q, a, img_rel

def build_messages(supports, img, q):
    content=[]
    for s in supports:
        content.append({"type":"image","image":s["image"]})
        content.append({"type":"text","text":INSTR+s["question"]})
        content.append({"type":"text","text":s["answer"]})
    if img:
        content.append({"type":"image","image":img})
    content.append({"type":"text","text":INSTR+q})
    return [{"role":"user","content":content}]

def gen(model, processor, msgs):
    text=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    images,_=process_vision_info(msgs)
    inputs=processor(text=[text],images=images,padding=True,return_tensors="pt").to("cuda")
    out=model.generate(**inputs,max_new_tokens=64)
    return processor.decode(out[0][inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--merged",required=True); ap.add_argument("--k",default="0,2,4")
    ap.add_argument("--qa",required=True); ap.add_argument("--pages",required=True)
    ap.add_argument("--train",default=TRAIN_FILE); ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--limit",type=int,default=0,help=">0时仅截取前N条 train/qa 做冒烟测试；0=全量")
    a=ap.parse_args()
    print("[CHECK] MERGED ==", a.merged)
    sf=next((os.path.join(a.merged,f) for f in os.listdir(a.merged) if f.endswith(".safetensors")), None)
    assert sf, "[FATAL] merged 无 safetensors，先 export"
    print("[CHECK] 权重修改时间 ==", time.strftime("%Y-%m-%d %H:%M:%S",time.localtime(os.path.getmtime(sf))))

    pages_index = build_pages_index(a.pages)
    print(f"[PAGES] pages 目录可用图片 = {len(pages_index)} 张（递归索引）")

    processor=AutoProcessor.from_pretrained(a.merged)
    model=Qwen2VLForConditionalGeneration.from_pretrained(a.merged,torch_dtype=torch.bfloat16,device_map="auto")
    qa=load(a.qa); train=load(a.train)
    if a.limit and a.limit>0:
        train=train[:a.limit]; qa=qa[:a.limit]
        

    # 训练池：解析每条，缺问/答 或 图真验打不开的 直接丢弃
    pool=[]; dropped=0
    for t in train:
        q,ans,img_rel=parse_item(t)
        if not q or not ans:
            dropped+=1; continue
        ip=check_img(pages_index, a.pages, img_rel)
        if not ip:
            dropped+=1; continue
        pool.append({"image":ip,"question":q,"answer":ans})
    print(f"[POOL] 可用 support = {len(pool)} 条（丢弃 {dropped} 条缺字段/缺图）")
    assert pool, "[FATAL] 训练池为空——检查 --train 文件与 --pages 图片"

    ks=[int(x) for x in a.k.split(",")]; results={}
    for k in ks:
        random.seed(a.seed); pairs=[]; skipped=0
        for it in qa:
            qg,ag,img_rel=parse_item(it)
            ans_ref = ag if isinstance(ag,list) else [ag]
            img=check_img(pages_index, a.pages, img_rel)
            if not img:                       # 评测图缺失/打不开 → 该题计0占位，跳过生成，不崩
                skipped+=1
                pairs.append(("", ans_ref))
                continue
            supports=random.sample(pool,k) if k>0 else []
            try:
                pred=gen(model,processor,build_messages(supports,img,qg))
            except Exception as e:
                skipped+=1; pred=""
                print(f"[WARN] 某题生成异常，计0跳过: {e}")
            pairs.append((pred, ans_ref))
        results[k]=evaluate(pairs)
        print(f"[k={k}] {json.dumps(results[k],ensure_ascii=False)}  (跳过 {skipped} 题无图/异常)")
    json.dump(results,open("fewshot_results.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
    try:
        import matplotlib.pyplot as plt
        xs=list(results); plt.plot(xs,[results[x]["EM"] for x in xs],marker="o",label="EM")
        plt.plot(xs,[results[x]["ANLS"] for x in xs],marker="s",label="ANLS")
        plt.xlabel("k-shot"); plt.ylabel("score"); plt.legend(); plt.grid(True,alpha=.3)
        plt.tight_layout(); plt.savefig("fewshot_curve.png",dpi=120); print("[OK] fewshot_curve.png")
    except Exception as e: print("[WARN] 曲线绘制跳过:",e)

if __name__=="__main__": main()