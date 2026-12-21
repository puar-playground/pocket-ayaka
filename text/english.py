"""English helpers: abbreviations spelled as letters, and numbers read as English words."""
import functools
import re

from .resources import asset_path

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

# written forms whose reading does not follow from the spelling
LEXICON = {"CI/CD": "CI CD", "Next.js": "Next J S", "Node.js": "Node J S", "Vue.js": "Vue J S", "R&B": "R and B",
           "C++": "C plus plus", "C#": "C sharp", "Wi-Fi": "WiFi", "VO2": "V O two", "H2O": "H two O",
           "CO2": "C O two", "PhD": "P H D", "DRAM": "D RAM", "SRAM": "S RAM", "UART": "U ART"}
LOWER_CASE_IS_WORD = {"LED", "ESP", "DAC", "VAR", "MED", "VIP"}  # in lower case an ordinary word or name


@functools.lru_cache(None)
def acronyms():
    """(read as letters: GPU -> G P U, read as a word: CUDA), from text/assets."""
    def read(name):
        return set(open(asset_path(name)).read().split())

    return read("acronyms_letters.txt"), read("acronyms_words.txt")


def apply_lexicon(text):
    for written in sorted(LEXICON, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(written)}(?![A-Za-z0-9])", LEXICON[written], text, flags=re.I)
    return text


def spell_abbreviations(text):
    """Abbreviations as separate letters (GPU -> G P U, gpus -> G P U's).

    Listed ones in capitals, or in lower case from three letters on; unlisted ones only in capitals and without a vowel
    (QPS). A text written wholly in capitals is left alone. Applying it twice changes nothing.
    """
    READ_AS_LETTERS, READ_AS_WORD = acronyms()
    shouting = not re.search(r"[a-z\u4e00-\u9fff]", text) and len(re.findall(r"[A-Z]{2,}", text)) > 2

    def spell(match):
        word, suffix = match.group(1), "'s" if match.group(2) else ""
        if not suffix and word[-1] == "s" and word.upper() not in READ_AS_LETTERS and word[:-1].upper() in READ_AS_LETTERS:
            word, suffix = word[:-1], "'s"  # plural: gpus
        upper = word.upper()
        if shouting or upper in READ_AS_WORD or not (word == upper or word == word.lower()):
            return match.group(0)
        listed = upper in READ_AS_LETTERS and (word == upper or len(word) > 2 and upper not in LOWER_CASE_IS_WORD)
        unlisted = word == upper and len(word) < 6 and not re.search("[AEIOUY]", upper)
        if listed or unlisted:
            return " ".join(upper) + suffix
        return match.group(0)

    return re.sub(r"(?<![A-Za-z'])([A-Z]{2,6}|[a-z]{3,6})('?s)?(?![A-Za-z'])", spell, text)


def cardinal(n):
    """English words of an integer below 10**12."""
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    for value, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= value:
            return cardinal(n // value) + " " + name + (" " + cardinal(n % value) if n % value else "")


def read_number(match):
    whole, fraction, percent = match.group(1).replace(",", ""), match.group(2), match.group(3)
    n = int(whole)
    if len(whole) > 12 or (len(whole) > 1 and whole[0] == "0"):
        words = " ".join(ONES[int(c)] for c in whole)
    elif not fraction and not percent and "," not in match.group(1) and (1100 <= n <= 1999 or 2010 <= n <= 2099):
        hundreds, rest = divmod(n, 100)  # a year: 1998 -> nineteen ninety eight, 2005 stays two thousand five
        words = cardinal(hundreds) + (" hundred" if not rest else " oh " + ONES[rest] if rest < 10 else " " + cardinal(rest))
    else:
        words = cardinal(n)
    if fraction:
        words += " point " + " ".join(ONES[int(c)] for c in fraction)
    if percent:
        words += " percent"
    return " " + words + " "


def english_numbers(text):
    """Symbols and numbers of an English clause in words: $5 -> five dollars, 98.5% -> ninety eight point five percent."""
    text = re.sub(r"(?<=[A-Za-z])-(?=\d)|(?<=\d)-(?=[A-Za-z])", " ", text).replace("&", " and ")
    text = re.sub(r"\$(\d[\d,.]*\d|\d)", r"\1 dollars", text)
    return re.sub(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(%)?", read_number, text)
