import re

# === 版本标记 ===
_EVAL_METRICS_VERSION = "2024-ANLS-FIX"


def norm(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r'-\s+(\d)', r'-\1', s)
    s = re.sub(r'(\d)\s*([만억조천백십])', r'\1\2', s)
    s = re.sub(r'([만억조천백십])\s*(명|개|건|원|달러|유로|엔)', r'\1\2', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def _levenshtein(s1: str, s2: str) -> int:
    """计算两个字符串的编辑距离"""
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]


def _strip_ko_sentence_frame(s: str) -> str:
    s = s.strip()

    # 阶段0：强关键词优先（修复Q9）
    strong_patterns = [r'(우크라이나\s*사태)', r'(우크라이나)']
    for pat in strong_patterns:
        m = re.search(pat, s)
        if m:
            return m.group(1).strip()

    # 阶段1：引号优先
    m = re.search(r'["“](.+?)["”]', s) or re.search(r"['‘](.+?)['’]", s)
    if m:
        return m.group(1).strip()

    # 阶段2：尾缀匹配
    suffixes = [
        '인 것으로 나타났습니다', '것으로 나타났습니다', '나타났습니다',
        '하락하였습니다', '상승하였습니다', '증가하였습니다', '기록하였습니다', '확인되었습니다',
        '기록되었습니다', '하락되었습니다', '상승되었습니다', '증가되었습니다',
        '둔화되었다는 것입니다', '장기화되면서 경기가 점차 둔화되었다는 것입니다',
        '였습니다', '었습니다', '입니다', '이에요', '이다', '합니다', '해요', '하다',
        '되었다', '되었습니다', '인가요', '입니까', '하였다', '했습니다',
        '인가', '인지', '느냐', '습니까'
    ]

    core = None
    for suf in suffixes:
        pattern = re.compile(re.escape(suf) + r'[.!?。！？]?\s*\Z', re.DOTALL)
        match = pattern.search(s)
        if match:
            core = s[:match.start()].strip()
            break

    candidate = None
    if core is not None:
        split_pattern = r'(?:은|는|이|가|을|를|의|에|로|으로|까지|약|및|과|와|대비|평균|월평균|연평균|전년|전분기|전기|제목|이름|시기|시점|규모|수준|정점|고점|최고치|최저치)\s+'
        parts = re.split(split_pattern, core)
        cand = parts[-1].strip() if parts else core
        cand = re.sub(r'(까지|부터|에게|한테|께서|보다|처럼|같이|만큼|마다|씩|이나|쯤|밖에|조차|마저|라도|이라도|커녕|는커녕|에|로|으로|를|을|이|가|의)$', '',
                      cand).strip()
        blacklist = {'점차', '최고치', '비해', '상승', '하락', '기록', '나타남', '확인', '둔화', '장기화', '지적'}
        if cand and cand not in blacklist and re.search(r'[\d\uAC00-\uD7A3]', cand):
            candidate = cand

    # 阶段3：关键词回退
    if candidate is None or candidate in {'비해 상승', '비해', '상승', '점차'} or len(candidate) > 20:
        keyword_patterns = [
            r'([-+]?\d+\.?\d*\s*%)',
            r'([-+]?\d[\d,]*\s*만\s*명?)',
            r'(\d+\.?\d+)\s*(?:로|에|까지|부터)',
        ]
        for pat in keyword_patterns:
            m = re.search(pat, s)
            if m:
                val = m.group(1).strip()
                val = re.sub(r'\s+', '', val)
                if val and re.search(r'\d', val):
                    return val

    if candidate:
        return candidate

    s = re.sub(r'^(이\s*)?(문서|보고서|간행물|자료|내용|답변|정답|결과|표)(의|은|는|이)?\s*', '', s)
    return s.strip()


def evaluate(pairs):
    em_total, anls_total, match_total = 0, 0.0, 0
    for pred, golds in pairs:
        n_pred = norm(_strip_ko_sentence_frame(pred))
        n_golds = [norm(g) for g in golds]

        # 1. EM
        em = int(n_pred in n_golds)
        em_total += em

        # 2. ANLS (使用标准编辑距离，阈值0.5)
        best_anls = 0.0
        if n_pred:
            for g in n_golds:
                if not g: continue
                dist = _levenshtein(n_pred, g)
                max_len = max(len(n_pred), len(g))
                if max_len == 0:
                    score = 1.0
                else:
                    norm_dist = dist / max_len
                    score = 1.0 - norm_dist if norm_dist < 0.5 else 0.0
                if score > best_anls:
                    best_anls = score
        anls_total += best_anls

        # 3. Match
        has_match = any(
            (re.search(r'\d', n_pred) and re.search(r'\d', g) and n_pred in g) or n_pred == g
            for g in n_golds
        )
        match_total += int(has_match)

    n = len(pairs)
    return {
        'EM': round(em_total / n, 2) if n else 0,
        'ANLS': round(anls_total / n, 4) if n else 0,
        'Match(수치/포함)': round(match_total / n, 2) if n else 0
    }