"""normalize(text): one canonical string of Hanzi, English words and the marks , . ? !

Chinese commas, colons, semicolons and dashes become ","; an ellipsis becomes "."; a run of marks collapses to its
strongest mark. Every text ends with . ? or ! and starts with a capital letter if it starts in English.
"""
import re
import unicodedata

from .chinese import chinese_numbers
from .english import apply_lexicon, english_numbers, spell_abbreviations

MARKS = {**dict.fromkeys("，、；：,;:—–～~", ","), **dict.fromkeys("。.…．", "."),
         "？": "?", "?": "?", "！": "!", "!": "!"}
MARK_STRENGTH = {",": 1, ".": 2, "!": 3, "?": 4}
HANZI = r"[\u4e00-\u9fff]"


def spoken_form(text):
    """Symbols and digits as words, decided clause by clause.

    Chinese numerals in a clause with Hanzi (the 5 of "5G" inside a Chinese sentence is read in Chinese),
    English words in a clause without Hanzi (I have 3 cats -> I have three cats). A clause of digits only follows
    the language of the rest of the text.
    """
    text = spell_abbreviations(apply_lexicon(text))
    has_chinese = re.search(HANZI, text)
    if not re.search(r"[0-9&]", text):
        return unicodedata.normalize("NFKC", text) if has_chinese else text

    # cut at marks; a comma or point between digits (1,024 / 98.5) is part of the number
    clauses = re.split(r"((?:(?<!\d)[,.]|[,.](?!\d)|[，。？！、；;?!])+)", text)
    spoken = []
    for clause in clauses:
        if not re.search(r"[0-9&]", clause):
            spoken.append(clause)
        elif re.search(HANZI, clause) or (has_chinese and not re.search(r"[A-Za-z]", clause)):
            clause = re.sub(r"(?<=[A-Za-z])-(?=\d)", " ", clause)
            spoken.append(chinese_numbers(re.sub(r"(?<=\d),(?=\d{3})", "", clause)))
        else:
            clause = re.sub(r" +", " ", english_numbers(clause))
            spoken.append(clause.rstrip() if len(clauses) > 1 else clause.strip())
    text = "".join(spoken)
    if has_chinese:
        return unicodedata.normalize("NFKC", text)
    return re.sub(r"(?<=[,.?!])(?=[A-Za-z])", " ", text).strip()


def keep_apostrophe(match, text):
    """An apostrophe right after a letter stays (cats'), any other loose apostrophe or hyphen becomes a space."""
    return "'" if match.group(0) == "'" and match.start() and text[match.start() - 1].isalpha() else " "


def strongest_mark(match):
    return max(re.findall(r"[,.?!]", match.group(0)), key=MARK_STRENGTH.get) + " "


def normalize(text):
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    text = spoken_form(text)
    text = re.sub(r"--+", ",", text)
    text = "".join(MARKS.get(c, c) for c in text)
    text = re.sub(r"[^\u4e00-\u9fffA-Za-z'\-,.?! ]", " ", text)
    text = re.sub(r"(?<![A-Za-z])['\-]+|['\-]+(?![A-Za-z])", lambda m: keep_apostrophe(m, text), text)
    text = re.sub(r"\s*([,.?!])(?:\s*[,.?!])*", strongest_mark, text)
    text = re.sub(r"\s+", " ", text).strip()
    # no spaces between Hanzi, or between Hanzi and a mark
    text = re.sub(r"(?<=[\u4e00-\u9fff,.?!]) (?=[\u4e00-\u9fff])|(?<=[\u4e00-\u9fff]) (?=[,.?!])", "", text)
    text = text.lstrip(",.?! ")
    if not text:
        return ""
    text = text.rstrip(", ")
    if text[-1] not in ".?!":
        text += "."
    return text[0].upper() + text[1:]
