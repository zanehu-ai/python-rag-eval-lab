"""Bilingual (CJK + Latin/Code) deterministic tokenizer and identifier extractor."""

from __future__ import annotations

import re

# 匹配包含连字符或下划线的规则编码、错误码、单号前缀，如 DG-LIQ-202, RT-EX-, ERR-4292, SHORT_PICK_SUSPEND
_CODE_PATTERN = re.compile(r"[A-Za-z]{1,12}(?:[-_][A-Za-z0-9]{1,20})+[-_]?")
# 匹配英文词、数字、版本号或小数，如 48, 1.50, un3480, hs, 8507.60
_ALNUM_PATTERN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
# 匹配连续中文字符片段
_CJK_RUN_PATTERN = re.compile(r"[\u4e00-\u9fff]+")

# 常见中英文停用词，避免高频率助词稀释 BM25 与重排特征权重
_ZH_STOPWORDS = frozenset(
    {
        "的",
        "了",
        "吗",
        "呢",
        "吧",
        "啊",
        "在",
        "和",
        "与",
        "及",
        "或",
        "是",
        "要",
        "需",
        "什么",
        "怎么",
        "如何",
        "哪些",
        "多少",
        "几",
        "可以",
        "能否",
        "还是",
        "如果",
        "当",
        "被",
        "给",
        "对",
        "会",
        "后",
        "前",
        "中",
        "内",
    }
)
_EN_STOPWORDS = frozenset(
    {"the", "is", "are", "a", "an", "of", "to", "in", "for", "and", "or", "on", "with", "vs"}
)


def tokenize_bilingual(text: str) -> list[str]:
    """Tokenize mixed Chinese/English technical text deterministically.

    - Preserves full rule codes and tracking prefixes (e.g., ``dg-liq-202``, ``rt-ex``).
    - Splits Latin words and numbers (including decimals).
    - Generates overlapping CJK character bigrams so domain terms match without an external dict.
    """
    lowered = text.lower()
    tokens: list[str] = []

    # 1. 保留完整编码及子片段
    for match in _CODE_PATTERN.finditer(lowered):
        raw_code = match.group(0).strip("-_")
        if len(raw_code) >= 3:
            tokens.append(raw_code)
            for part in re.split(r"[-_]", raw_code):
                if len(part) >= 2 and part not in _EN_STOPWORDS:
                    tokens.append(part)

    # 2. 提取英文词与数字
    for match in _ALNUM_PATTERN.finditer(lowered):
        word = match.group(0)
        if word in _EN_STOPWORDS:
            continue
        if len(word) >= 2 or word.isdigit():
            tokens.append(word)

    # 3. 对中文连续字块做 bigram 切分，保留单字高区分词（仅限单字独立片段）
    for match in _CJK_RUN_PATTERN.finditer(lowered):
        run = match.group(0)
        if len(run) == 1:
            if run not in _ZH_STOPWORDS:
                tokens.append(run)
            continue
        for idx in range(len(run) - 1):
            bigram = run[idx : idx + 2]
            if bigram in _ZH_STOPWORDS:
                continue
            tokens.append(bigram)

    return tokens


def extract_identifiers(text: str) -> set[str]:
    """Extract high-salience exact identifiers (rule codes, numbers, prefixes, uppercase acronyms)."""
    identifiers: set[str] = set()

    for match in _CODE_PATTERN.finditer(text):
        cleaned = match.group(0).strip("-_").lower()
        if len(cleaned) >= 3:
            identifiers.add(cleaned)

    # 匹配包含数字与字母的混合编码（如 UN3480, HS8507, 40P01）或 >=3 位关键状态/阈值数值（如 409, 23503, 5000, 6000）以及大写专有缩写
    for match in re.finditer(r"\b(?:[A-Za-z]+\d+[A-Za-z0-9]*|\d+[A-Za-z]+[A-Za-z0-9]*|\d{3,6}|[A-Z]{2,10})\b", text):
        token = match.group(0).lower()
        if len(token) >= 2 and token not in _EN_STOPWORDS:
            identifiers.add(token)

    return identifiers
