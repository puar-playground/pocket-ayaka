"""Mandarin helpers: Arabic numbers read in Chinese, tone-numbered pinyin, and word boundaries."""
import re

DIGITS = "零一二三四五六七八九"
UNITS = ["", "十", "百", "千"]
GROUP_UNITS = ["", "万", "亿"]


def four_digits_to_chinese(n):
    """0 < n < 10000 in Chinese numerals, keeping the inner zeros (1005 is read "one thousand zero five")."""
    words, pending_zero = "", False
    for power in range(3, -1, -1):
        digit = n // 10 ** power % 10
        if digit == 0:
            pending_zero = bool(words)
            continue
        if pending_zero:
            words += "零"
            pending_zero = False
        words += DIGITS[digit] + UNITS[power]
    return words


def integer_to_chinese(n):
    if n == 0:
        return "零"
    groups, words = [], ""
    while n:
        groups.append(n % 10000)
        n //= 10000
    for i in range(len(groups) - 1, -1, -1):
        group = groups[i]
        if group == 0:
            if words and not words.endswith("零"):
                words += "零"
            continue
        if words and group < 1000 and not words.endswith("零"):
            words += "零"
        words += four_digits_to_chinese(group) + GROUP_UNITS[i]
    words = words.rstrip("零")
    if words.startswith("一十"):
        words = words[1:]
    return words


def digits_to_chinese(digits):
    return "".join(DIGITS[int(c)] for c in digits)


def read_number(match):
    whole, fraction, percent, year = match.group(1), match.group(2), match.group(3), match.group(4)
    if fraction is None and percent is None and year == "年" and len(whole) == 4:
        return digits_to_chinese(whole) + year
    if (len(whole) > 1 and whole.startswith("0")) or len(whole) > 12:
        words = digits_to_chinese(whole)
    else:
        words = integer_to_chinese(int(whole))
    if fraction is not None:
        words += "点" + digits_to_chinese(fraction)
    if percent is not None:
        words = "百分之" + words
    return words + year


def chinese_numbers(text):
    """Arabic numbers in Chinese words. Dash-joined digit groups (phone numbers, codes) are read digit by digit."""
    text = re.sub(r"\d+(?:-\d+)+", lambda m: "-".join(digits_to_chinese(g) for g in m.group(0).split("-")), text)
    return re.sub(r"(\d+)(?:\.(\d+))?(%)?(年?)", read_number, text)


def to_pinyin(hanzi):
    """Tone-numbered pinyin of a Hanzi-only string, one syllable per character (neutral tone = 5)."""
    from pypinyin import Style, lazy_pinyin

    syllables = lazy_pinyin(hanzi, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda x: list(x))
    if len(syllables) != len(hanzi):  # never seen for Hanzi-only input; fall back to one character at a time
        syllables = [lazy_pinyin(c, style=Style.TONE3, neutral_tone_with_five=True)[0] for c in hanzi]
    return syllables


def word_ends(hanzi):
    """Character offsets where the words end, from pypinyin's phrase segmentation (the dictionary that also resolves
    polyphones). Only used to choose where an over-long clause is cut."""
    try:
        from pypinyin.seg.mmseg import seg

        words = list(seg.cut(hanzi))
    except Exception:
        words = list(hanzi)
    ends, position = [], 0
    for word in words:
        position += len(word)
        ends.append(position)
    return ends
