import json
import re
import unicodedata
from Levenshtein import ratio as levenshtein_ratio
import os

# ================= 配置区 =================
EVAL_FILE = r"F:\BS\docs_lm_ko\data\eval\ko_doc_qa.json"  # 确保路径正确


# ==========================================

def normalize_text(s):
    """清洗文本：去空格、转小写、统一字符"""
    if not s: return ""
    s = str(s)  # 防止数字类型报错
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r'[^\w\s]', '', s)
    s = re.sub(r'\s+', '', s)
    return s.strip().lower()


def calculate_metrics(pred, gold_list):
    """计算 EM, ANLS, Fuzzy"""
    pred_norm = normalize_text(pred)

    em_score = 0.0
    anls_score = 0.0
    fuzzy_score = 0.0

    # 确保 gold_list 是列表
    if isinstance(gold_list, str):
        gold_list = [gold_list]

    for gold in gold_list:
        gold_norm = normalize_text(gold)

        # 1. Exact Match
        if pred_norm == gold_norm:
            em_score = 1.0

        # 2. ANLS (归一化编辑距离)
        lev_ratio = levenshtein_ratio(pred_norm, gold_norm)
        # ANLS 公式: 如果相似度 > 0.5 则计入，否则为 0
        current_anls = lev_ratio if lev_ratio >= 0.5 else 0.0
        anls_score = max(anls_score, current_anls)

        # 3. Fuzzy Match (直接取最高相似度)
        fuzzy_score = max(fuzzy_score, lev_ratio)

    return em_score, anls_score, fuzzy_score


def main():
    print(f"--- 开始调试评估: {EVAL_FILE} ---")

    if not os.path.exists(EVAL_FILE):
        print(f"错误: 找不到文件 {EVAL_FILE}")
        return

    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # === 核心修复：自动识别数据结构 ===
    data_list = []
    if isinstance(raw_data, list):
        # 情况 A: 直接是列表 [{...}, {...}]
        data_list = raw_data
    elif isinstance(raw_data, dict):
        # 情况 B: 是字典，尝试找常见的 Key
        # 优先找 'data', 'questions', 'items'，如果没有就取第一个 value
        for key in ['data', 'questions', 'items', 'annotations']:
            if key in raw_data and isinstance(raw_data[key], list):
                data_list = raw_data[key]
                print(f"检测到嵌套结构，已自动提取 '{key}' 字段。")
                break
        if not data_list:
            # 兜底：取字典的第一个值（假设它是列表）
            first_val = list(raw_data.values())[0]
            if isinstance(first_val, list):
                data_list = first_val
                print(f"未找到标准Key，已自动提取第一个字段作为数据列表。")
            else:
                print("错误: 无法从 JSON 中解析出题目列表。请检查文件格式。")
                return
    else:
        print("错误: JSON 格式未知。")
        return

    print(f"共加载 {len(data_list)} 条测试数据。\n")

    total_em = 0
    total_anls = 0
    total_fuzzy = 0

    for i, item in enumerate(data_list):
        # 兼容不同的字段名
        q_id = item.get('id', i + 1)
        question = item.get('question', '')
        # 答案可能是字符串也可能是列表
        answers = item.get('answer', item.get('answers', []))
        prediction = item.get('prediction', item.get('pred', ''))  # 假设预测结果也在里面，或者你需要手动填入

        # 如果没有 prediction 字段，说明还没跑模型，这里模拟一个假数据用于测试代码逻辑
        if not prediction:
            prediction = "测试用假答案"
            print(f"[注意] 第 {i + 1} 条数据没有 'prediction' 字段，使用模拟数据进行代码逻辑测试。")

        em, anls, fuzzy = calculate_metrics(prediction, answers)

        total_em += em
        total_anls += anls
        total_fuzzy += fuzzy

        print(f"Q{i + 1} | 问: {question[:20]}...")
        print(f"    | 标答: {answers}")
        print(f"    | 预测: {prediction}")
        print(f"    | 结果: EM={em}, ANLS={anls:.2f}, Fuzzy={fuzzy:.2f}")
        print("-" * 30)

    count = len(data_list)
    print(f"\n=== 最终统计 ===")
    print(f"EM:     {total_em / count:.4f} ({total_em}/{count})")
    print(f"ANLS:   {total_anls / count:.4f}")
    print(f"Fuzzy:  {total_fuzzy / count:.4f}")


if __name__ == "__main__":
    main()