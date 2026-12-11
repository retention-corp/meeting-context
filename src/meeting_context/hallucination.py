"""Multilingual ASR / Whisper hallucination and trailing repetition filter."""
from __future__ import annotations

import re
from typing import Any

CONSECUTIVE_HALLUCINATION_RUN_MIN = 3

HALLUCINATION_PATTERNS: dict[str, tuple[str, ...]] = {
    "en": (
        r"Thanks\s+for\s+watching",
        r"Thank\s+you\s+for\s+watching",
        r"Please\s+subscribe",
        r"Like\s+and\s+subscribe",
        r"Subtitles\s+by",
        r"Captioned\s+by",
    ),
    "ko": (
        r"자막\s*by",
        r"시청해\s*주셔서\s*감사합니다",
        r"구독과\s*좋아요",
        r"다음\s*영상에서\s*만나요",
        r"MBC\s*뉴스",
        r"KBS\s*뉴스",
        r"SBS\s*뉴스",
        r"감사합니다\.\s*감사합니다",
    ),
    "ja": (
        r"ご視聴ありがとうございました",
        r"ご視聴ありがとうございます",
        r"字幕(?:提供|制作|作成|[:：])",
        r"チャンネル登録",
    ),
    "zh": (
        r"感谢观看",
        r"感謝觀看",
        r"谢谢观看",
        r"謝謝觀看",
        r"字幕(?:提供|制作|組|组|由|[:：])",
        r"请订阅",
        r"請訂閱",
        r"欢迎订阅",
    ),
    "de": (
        r"Untertitel\s+von",
        r"Vielen\s+Dank\s+fürs\s+Zuschauen",
        r"Danke\s+fürs\s+Zuschauen",
        r"Bitte\s+abonnieren",
    ),
    "fr": (
        r"Sous-titres",
        r"Merci\s+d['’]avoir\s+regardé",
        r"N['’]oubliez\s+pas\s+de\s+vous\s+abonner",
    ),
    "es": (
        r"Subtítulos",
        r"Gracias\s+por\s+ver",
        r"No\s+olvides\s+suscribirte",
    ),
}

HALLUCINATION_RE = re.compile(
    "|".join(pat for patterns in HALLUCINATION_PATTERNS.values() for pat in patterns),
    re.IGNORECASE,
)

_PUNCT_RE = re.compile(r"[\s.,!?;:·…\"'()\[\]~、。！？，；：「」『』（）【】《》・]+")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def normalize_text(text: str) -> str:
    return _PUNCT_RE.sub("", text).lower()


def _has_whitespace_token_loop(tokens: list[str]) -> bool:
    norm_tokens = [tok for tok in (normalize_text(x) for x in tokens) if tok]
    if len(norm_tokens) >= 4 and len(set(norm_tokens)) == 1:
        return True
    if len(norm_tokens) < 6:
        return False
    for n in (1, 2, 3, 4):
        if len(norm_tokens) < n * 3:
            continue
        unit = norm_tokens[:n]
        matches = sum(
            1
            for i in range(0, len(norm_tokens) - n + 1, n)
            if norm_tokens[i : i + n] == unit
        )
        if matches >= 3 and matches * n >= len(norm_tokens) * 0.75:
            return True
    return False


def _has_cjk_char_loop(norm: str) -> bool:
    if len(norm) < 6 or not _CJK_CHAR_RE.search(norm):
        return False
    max_unit = min(16, len(norm) // 3)
    for u in range(1, max_unit + 1):
        min_repeats = 5 if u == 1 else (4 if u == 2 else 3)
        if len(norm) < u * min_repeats:
            continue
        max_start = min(3, len(norm) - u * min_repeats + 1)
        for start in range(max_start):
            unit = norm[start : start + u]
            matches = sum(
                1
                for i in range(start, len(norm) - u + 1, u)
                if norm[i : i + u] == unit
            )
            if matches >= min_repeats and matches * u >= len(norm) * 0.75:
                return True
    return False


def is_hallucination_text(text: str) -> bool:
    if not text or not text.strip():
        return True
    if HALLUCINATION_RE.search(text):
        return True
    tokens = text.strip().split()
    if _has_whitespace_token_loop(tokens):
        return True
    return _has_cjk_char_loop(normalize_text(text))


def drop_hallucination_segments(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop Whisper filler loops and subtitle credits.

    - Drops segments matching known subtitle-credit patterns or internal repetition loops.
    - Drops consecutive runs of 3+ identical normalized texts entirely.
    - For a run of 2 identical consecutive segments, keeps only the first (common Whisper tail echo).
    Returns (filtered_segments, dropped_count).
    """
    kept: list[dict[str, Any]] = []
    i = 0
    n = len(segments)
    while i < n:
        txt = str(segments[i].get("text", "")).strip()
        if is_hallucination_text(txt):
            i += 1
            continue
        key = normalize_text(txt)
        j = i + 1
        while j < n and key and normalize_text(str(segments[j].get("text", ""))) == key:
            j += 1
        if j - i < CONSECUTIVE_HALLUCINATION_RUN_MIN:
            kept.append(segments[i])
        i = j
    return kept, n - len(kept)
