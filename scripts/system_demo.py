# -*- coding: utf-8 -*-
# =====================================================================
#  系统演示 (Streamlit)  —  毕业설계  시스템 데모
#  功能: 上传/选择文档页面图 + 输入问题 -> 模型作答 + 不确定性可视化
#        (token 级熵热力着色 + 整体置信度仪表), 直观展示模型「知道自己不知道」。
#  运行(在 scripts 目录, 全程 CMD):
#    pip install streamlit            # 若未装
#    streamlit run system_demo.py -- --merged F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4 --pages F:\BS\docs_lm_ko\outputs\pages
#  浏览器自动打开 http://localhost:8501
# =====================================================================
import os, math, html
import numpy as np
import torch
import streamlit as st
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

INSTR = "질문에 대해 답(수치·단어·년도 등 핵심만)만 출력하세요. 설명·문장 금지. 질문: "

@st.cache_resource(show_spinner="모델 로드 중... (首次约 30 秒)")
def load_model(merged):
    processor = AutoProcessor.from_pretrained(merged)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        merged, torch_dtype=torch.bfloat16, device_map="auto")
    return model, processor

def generate_with_heatmap(model, processor, img, q, max_new_tokens=64):
    # 방어: 문인로 주소(str/bytes)나 URL이고, PIL.Image(로드 가능 객첳)이면 그대로 사용.
    # 그 외(UploadedFile 등)는 PIL.Image로 규범화.
    if not isinstance(img, (str, bytes)) and not hasattr(img, "load"):
        from PIL import Image
        try:
            img.seek(0)
        except Exception:
            pass
        img = Image.open(img).convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": INSTR + q}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(msgs)
    inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")
    in_len = inputs.input_ids.shape[1]
    out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                         output_scores=True, return_dict_in_generate=True, do_sample=False)
    seq = out.sequences[0]; new_ids = seq[in_len:]
    tokens, entropies, logps = [], [], []
    tok = processor.tokenizer
    for t, logits in enumerate(out.scores):
        lg = logits[0].float()
        logp = torch.log_softmax(lg, dim=-1); p = logp.exp()
        entropies.append(-(p * logp).sum().item())
        if t < new_ids.shape[0]:
            tid = new_ids[t].item()
            logps.append(logp[tid].item())
            tokens.append(tok.decode([tid]))
    pred = processor.decode(new_ids, skip_special_tokens=True).strip()
    mean_ent = float(np.mean(entropies)) if entropies else 0.0
    conf = math.exp(float(np.mean(logps))) if logps else 0.0
    return pred, tokens, entropies, conf

def color_for_entropy(e, lo, hi):
    """熵越高 -> 越红(不确定), 越低 -> 越绿。线性插值。"""
    if hi - lo < 1e-6:
        t = 0.5
    else:
        t = (e - lo) / (hi - lo)
    t = max(0.0, min(1.0, t))
    r = int(40 + t * 200); g = int(180 - t * 150); b = int(80)
    return f"rgb({r},{g},{b})"

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=r"F:\BS\docs_lm_ko\outputs\merged_qwen2vl_ko_doc_v4")
    ap.add_argument("--pages", default=r"F:\BS\docs_lm_ko\outputs\pages")
    args, _ = ap.parse_known_args()
    merged = os.environ.get("MERGED", args.merged)
    pages = os.environ.get("PAGES", args.pages)

    st.set_page_config(page_title="DocSLM 不确定性可视化 데모", layout="wide")
    st.title("📊 DocSLM 기반 한국어 문서 차트/표 QA — 불확실성 시각화 데모")

    with st.sidebar:
        st.header("설정")
        st.text_input("병합 가중치 경로 (merged)", merged, key="merged_in")
        st.text_input("페이지 이미지 폴더 (pages)", pages, key="pages_in")
        st.caption("좌측에서 이미지를 업로드하거나, pages 폴더의 샘플을 선택하세요.")

    model, processor = load_model(st.session_state.get("merged_in", merged))

    left, right = st.columns([1, 1])
    with left:
        st.subheader("① 문서 페이지 & 질문")
        upload = st.file_uploader("이미지 업로드", type=["png", "jpg", "jpeg"], key="up")
        page_files = []
        pdir = st.session_state.get("pages_in", pages)
        if os.path.isdir(pdir):
            page_files = sorted([f for f in os.listdir(pdir)
                                 if f.lower().endswith((".png", ".jpg", ".jpeg"))])[:50]
        img_path = None
        if upload is not None:
            # streamlit file_uploader 반환값은 UploadedFile 객첳이다.
            # qwen_vl_utils는 경로/원거 주소/PIL.Image 만 취발하며
            # UploadedFile에는 startswith가 없어 AttributeError가 발생한다 -> PIL.Image로 변환.
            from PIL import Image
            try:
                upload.seek(0)
            except Exception:
                pass
            img_obj = Image.open(upload).convert("RGB")
            img_path = img_obj
            st.image(img_obj, use_container_width=True)
        elif page_files:
            pick = st.selectbox("pages 폴더 샘플 선택", page_files)
            img_path = os.path.join(pdir, pick); st.image(img_path, use_container_width=True)
        else:
            st.info("업로드하거나 pages 폴더에 이미지가 필요합니다.")
        q = st.text_input("질문 (한국어)", "2022년 미국 소비자물가 상승률 고점은 몇 %인가요?")

    with right:
        st.subheader("② 답변 & 불확실성")
        run = st.button("🚀 답변 생성 (Run)", type="primary")
        if run and img_path and q:
            try:
                pred, toks, ents, conf = generate_with_heatmap(model, processor, img_path, q)
                mean_ent = float(np.mean(ents)) if ents else 0.0
                # 整体不确定性仪表
                c1, c2 = st.columns(2)
                c1.metric("시퀀스 평균 확률 (confidence)", f"{conf:.3f}")
                c2.metric("평균 token 엔트로피 (uncertainty)", f"{mean_ent:.3f}")
                # 熵越高置信越低 -> 风险标签
                if conf >= 0.8:
                    st.success("✅ 모델이 '알고 있다'고 판단 (저불확실성)")
                elif conf >= 0.5:
                    st.warning("⚠️ 중간 불확실성 — 검토 권장")
                else:
                    st.error("🔴 높은 불확실성 — '모를 수 있다'고 표시 (검증/거절 권장)")
                # token 热力
                st.markdown("**토큰별 불확실성 히트맵** (🟩 확신 / 🟧 모름)")
                if toks:
                    lo, hi = min(ents), max(ents)
                    spans = []
                    for tk, e in zip(toks, ents):
                        bg = color_for_entropy(e, lo, hi)
                        spans.append(
                            f'<span style="background:{bg};color:#fff;padding:2px 4px;'
                            f'margin:1px;border-radius:4px;display:inline-block;" '
                            f'title="entropy={e:.3f}">{html.escape(tk)}</span>')
                    st.markdown("".join(spans), unsafe_allow_html=True)
                st.text_input("최종 답변 (plain)", pred, disabled=True)
            except Exception as ex:
                st.exception(ex)
        elif run:
            st.warning("이미지와 질문을 먼저 입력하세요.")

if __name__ == "__main__":
    main()
