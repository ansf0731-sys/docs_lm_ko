from eval_metrics import norm, _strip_ko_sentence_frame, evaluate, _EVAL_METRICS_VERSION
import eval_metrics

print(f"LOADED: {eval_metrics.__file__}")
print(f"FUNC: {_strip_ko_sentence_frame('테스트입니다.')}")

# 您的原始测试数据 (20题)
pairs = [
    ('이 문서의 제목은 "2022년 중 세계경제 동향과 향후 전망"입니다.', ['2022년 중 세계경제 동향과 향후 전망']),
    ('이 보고서가 실린 간행물의 이름은 "조사통계일보 제77권 제1호 (2023.1)"입니다.', ['조사통계월보', '조사 통계 월보']),
    ('이 간행물의 발간 시기는 2023년 1월입니다.', ['2023년 1월', '2023.1', '제77권 제1호(2023.1)']),
    ('2022년 1/4분기의 미국 GDP 성장률(전기대비 연율)은 약 -1.6%입니다.', ['-1.6', '-1.6%', '마이너스 1.6%']),
    ('2022년 2/4분기는 미국 GDP 성장률의 약 1.6%와 약 0.6%로 기록되었습니다.', ['-0.6', '-0.6%', '마이너스 0.6%']),
    ('2022년 중 미국 비농가 취업자는 월평균 38만명 증가하였습니다.', ['38', '38만', '38만명', '38만명']),
    ('미국 실업률은 12월에 3.5%까지 하락하였습니다.', ['3.5', '3.5%']),
    ('미국 소비자물가 상승률이 6월에 기록한 정점(고점)은 9.1%인가요.', ['9.1', '9.1%']),
    ('유로지역 경제가 2022년 중 둔화되는 데 주요 원인으로 지적된 사태는 우크라이나 사태가 장기화되면서 경기가 점차 둔화되었다는 것입니다.', ['우크라이나 사태', '우크라이나']),
    ('유로지역 실업률은 통계 작성 이래 가장 낮은 수준으로 6.5%를 기록하였습니다.', ['6.5', '6.5%']),
    ('유로지역 소비자물가 상승률(HICP 기준)이 지난 10월에 기록한 최고치는 약 10.6%인 것으로 나타났습니다.', ['10.6', '10.6%']),
    ('스페인의 실업률은 3.5%입니다.', ['12.8', '12.8%']),
    ('소비자물가는 신선식품 제외로 11월 3.7%로 1981년 12월 이후 40여년 만의 최고치를 기록하였습니다.', ['3.7', '3.7%']),
    ('11월 1.35로 전년도 말(1.17)에 비해 상승하였다.', ['1.35']),
    ('2022년 도시조사실업률은 5.6%입니다.', ['5.6', '5.6%']),
    ('2022년 도시지역 신규취업자수는 1,206만명으로 나타났습니다.', ['1,206', '1206', '1,206만', '1206만', '1,206만명', '1206만명']),
    ('인도의 경상수지 적자 규모(GDP 대비, 3/4분기, 2013년 이후 최대)는 약 4.9%입니다.', ['-4.9', '-4.9%', '4.9', '4.9%']),
    ('기타 원자재가격은 전년 평균 대비 10.6% 상승하였습니다.', ['10.6', '10.6%']),
    ('비철금속가격(LMEX 비철금속지수 기준)은 전년 대비 2.8% 상승하였습니다.', ['2.8', '2.8%']),
    ('<표 11>에서 IMF가 전망한 2023년 세계경제 성장률은 3.2%입니다.', ['2.7', '2.7%'])
]

em_sum, anls_sum, match_sum = 0, 0.0, 0

for i, (raw_pred, golds) in enumerate(pairs):
    # 统一使用归一化后的结果进行打印和计算
    n_pred = norm(_strip_ko_sentence_frame(raw_pred))
    n_golds = [norm(g) for g in golds]

    # 计算单题指标
    em = int(n_pred in n_golds)

    # ANLS (与eval_metrics中逻辑保持一致)
    best_anls = 0.0
    if n_pred:
        for g in n_golds:
            if not g: continue
            dist = eval_metrics._levenshtein(n_pred, g)
            max_len = max(len(n_pred), len(g))
            if max_len == 0:
                score = 1.0
            else:
                norm_dist = dist / max_len
                score = 1.0 - norm_dist if norm_dist < 0.5 else 0.0
            if score > best_anls: best_anls = score

    has_match = any(
        (eval_metrics.re.search(r'\d', n_pred) and eval_metrics.re.search(r'\d', g) and n_pred in g) or n_pred == g
        for g in n_golds
    )

    em_sum += em
    anls_sum += best_anls
    match_sum += int(has_match)

    print(f"Q{i + 1:02d} | EM={em} | norm(_strip_ko_sentence_frame(pred))='{n_pred}' | norm(golds)={n_golds}")

n = len(pairs)
final_res = {
    'EM': round(em_sum / n, 2) if n else 0,
    'ANLS': round(anls_sum / n, 4) if n else 0,
    'Match(수치/포함)': round(match_sum / n, 2) if n else 0
}

print("\n=== 최종 결과 ===")
print(final_res)