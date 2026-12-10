# DocSLM 기반 한국어 장문 문서 차트·표 QA 및 불확실성 시각화
# DocSLM-based Korean Long-document Chart/Table QA with Uncertainty Visualization

> 졸업설계 (Graduation Design) · 경희대학교 컴퓨터공학과
> GUOYANRONG (2020105799) · 지도교수: 성무진 (Advisor: Moojin Seong)

문서 이미지에서 **차트·표의 수치를 정확히 찾아 답하는 VLM 모델**을 학습하고,
더 나아가 모델이 **"자신이 모르는 답"을 스스로 인지**하도록 토큰 엔트로피 기반
**불확실성 평가(ECE·AUROC)** 와 **실시간 시각화 데모(Streamlit)** 를 구현한 프로젝트입니다.

---

## 1. 핵심 결과 (Key Results)

| 항목 | 지표 | 값 |
|---|---|---|
| 성능 (V4, offline concise prompt) | EM / ANLS | **0.80** |
| 기본 프롬프트 성능 | EM | 0.775 (31/40) |
| Few-shot 최적 (V4) | k=2 → EM / ANLS | 0.6 / 0.71 |
| 불확실성 교정 | **ECE** | **0.163** |
| 정오답 식별력 | **AUROC** | **0.878** |
| 평균 엔트로피 | 정답 vs 오답 | 0.159 vs 0.611 (≈3.8배) |

> 모델이 오답을 낼 때 엔트로피가 약 3.8배 높아짐 → **틀릴 때 높은 불확실성 신호를 보냄**을 정량적으로 확인.

---

## 2. 디렉터리 구조 (Project Structure)

```
docs_lm_ko/
├─ scripts/                       # 실행 스크립트 (실행 진입점)
│   ├─ eval_metrics.py            # EM/ANLS/Match 정오답 판정 (공통 모듈)
│   ├─ uncertainty_eval.py        # 토큰 엔트로피 → ECE / AUROC 산출
│   ├─ offline_infer.py           # 오프라인 추론 + 실패 사례 + Prompt A/B
│   └─ system_demo.py             # Streamlit 실시간 불확실성 시각화 데모
├─ llama_factory_data/            # 학습/평가 데이터 (json)
│   ├─ ko_doc_qa_train.json
│   └─ ko_doc_qa_eval.json
├─ outputs/                       # 학습 가중치·추론 결과
│   ├─ merged_qwen2vl_ko_doc_v4/  # v4 병합 가중치 (Git 미포함, §6 참조)
│   ├─ pages/                     # 문서 페이지 이미지
│   ├─ uncertainty/               # ECE/AUROC 산출물
│   └─ offline_validation/        # 오프라인 검증 산출물
├─ chart_aug/                     # 차트 데이터 증강 중간 산출물
└─ README.md
```

---

## 3. 환경 설정 (Environment)

```bash
# conda 환경 예시
conda create -n docs_lm python=3.10 -y
conda activate docs_lm

pip install torch transformers accelerate peft
pip install llamafactory        # 학습 파이프라인
pip install streamlit matplotlib pandas numpy  # 데모·시각화
```

- GPU: 1장 (Qwen2-VL-2B, 추론 시 VRAM 약 6GB 이상 권장)
- OS: Windows / Linux 무관 (본 실험은 Windows 환경에서 수행)

---

## 4. 데이터 (Data)

총 **886건**을 증강·정제하여 train **709건** / eval **177건** 으로 구성했습니다
(이미지 결측치 86건 자동 제외).

| 출처 | 건수 | 용도 |
|---|---|---|
| ChartQA (공개 데이터셋) | 800 | 수치 질의응답 능력 강화 |
| CORD-v2 (영수증/문서 구조화) | 66 | 문서 구조화 |
| 자체 증강 (Paraphrasing) | 20 | 기존 샘플 변형 확장 |

> `llama_factory_data/ko_doc_qa_*.json` 은 LlamaFactory ShareGPT 포맷
> (`conversations` + `images`) 을 따릅니다.

---

## 5. 실행 방법 (Run)

> 아래 모든 명령은 **저장소 루트(`docs_lm_ko/`)** 에서 실행합니다.
> (All commands below run from the repository root `docs_lm_ko/`.)

### 5.1 불확실성 평가 (ECE / AUROC)
```bash
python scripts/uncertainty_eval.py \
  --merged outputs/merged_qwen2vl_ko_doc_v4 \
  --qa llama_factory_data/ko_doc_qa_eval.json \
  --pages outputs/pages \
  --limit 40
```
산출물: `uncertainty_per_item.csv`, `uncertainty_summary.json`,
`uncertainty_reliability.png` (ECE), `uncertainty_auroc.png` (AUROC).

### 5.2 오프라인 추론 검증 + Prompt A/B
```bash
python scripts/offline_infer.py \
  --merged outputs/merged_qwen2vl_ko_doc_v4 \
  --qa llama_factory_data/ko_doc_qa_eval.json \
  --pages outputs/pages \
  --limit 40
```
산출물: `offline_summary.json`, `offline_failures.csv`,
`prompt_ab_summary.json`, `offline_per_item.csv`.

### 5.3 시스템 데모 (Streamlit)
```bash
streamlit run scripts/system_demo.py -- \
  --merged outputs/merged_qwen2vl_ko_doc_v4 \
  --pages outputs/pages
```
> 윈도우 CMD 기준 경로 표기입니다. Linux/macOS에서는 구분자를 `/` 로 적어 주세요.
> 성공 시 브라우저 `http://localhost:8501` 이 자동으로 열립니다.

브라우저 `localhost:8501` 에서 문서 이미지 업로드 + 질문 입력 →
답변과 함께 **토큰별 엔트로피 히트맵**(초록=확신 / 빨강=모름) 확인.

## 6. 학습 가중치에 대하여 (About Model Weights)

기본 백본은 **Qwen2-VL-2B** 이며, LoRA 어댑터를 **LlamaFactory** 로 학습한 뒤
병합(merge)하여 `merged_qwen2vl_ko_doc_v4` 를 생성했습니다.

가중치 파일(약 3.8GB, 3-split safetensors)은 용량 문제로 **Git 저장소에 포함하지 않습니다.**
재현을 원하시는 분은 LlamaFactory 로 LoRA 학습 후 export/merge 하시면 됩니다.

`scripts/` 스크립트는 추론 시 **반드시 v4 병합 가중치를 로드하는지 [CHECK] 로 검증**합니다
(수정시간·파일크기 출력 → 구버전 가중치 로딩 방지).

---

## 7. 실패 사례 분석 (Failure Analysis)

오프라인 검증에서 9건의 오답을 3유형으로 분류했습니다:
1. **도메인 외 잡음** (2건): 영수증(CORD-v2) 영역 편향 → 금표 빈 곳에 명세 출력
2. **수치 판독 오류** (6건): 차트 축·막대 값 오판
3. **이진 분류 반전** (1건): Yes/No 뒤집힘

간결 프롬프트 A/B 로 EM 0.775 → 0.80 (+0.025) 개선. 잔존 오류는 대부분
**수치 판독** 문제라 형식 개선의 한계를 확인.

---

## 8. 한계 및 향후 계획 (Limitations & Future Work)

- 도메인 정합(한국어 장문 문서) 차트 증강 확충
- OCR 강화로 수치 판독 오류 감소
- 신뢰도 임계값 필터로 저신뢰 답변 자동复核 요청
- DocSLM 공개 가중치 확보 시 동일 파이프라인 대체 실험

---

## 9. 참고문헌 (References)

1. Mathew, M. et al. *DocVQA: The Benchmark.* 2021.
2. Masry, A. et al. *ChartQA: A Benchmark for QA.* ACL Findings 2022.
3. Park, J. et al. *CORD: A Consolidated Receipt Dataset.* SIGMLe 2019.
4. Guo, C. et al. *On Calibration of Modern Neural Networks.* ICML 2017.
5. Bai, J. et al. *Qwen2-VL: Enhancing Vision-Language Model.* 2024.
6. Zheng, Y. et al. *LlamaFactory: Unified Fine-Tuning.* ICLR 2024.

---

## 10. 라이선스 / 연락처

본 저장소는 교육·연구 목적으로 작성되었습니다.
의견·질문은 작성자(GUOYANRONG)에게 연락 바랍니다.
