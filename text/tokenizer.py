"""encode(text) -> token ids.

English runs keep their spelling and go through the English sentencepiece model of Pocket TTS (ids 0..3999), together
with their marks. Every Hanzi becomes one tone-numbered syllable token ("jin1"), ids from 4000 on. A mark right after
a Hanzi is the English model's own mark piece, so prosody learned in English carries over.
"""
import functools
import json
import os
import re

from .chinese import to_pinyin
from .normalize import normalize

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
NUM_ENGLISH_TOKENS = 4000
RUNS = re.compile(r"([\u4e00-\u9fff]+)|([A-Za-z][A-Za-z'\- ]*)|([,.?!]+)")


@functools.lru_cache(None)
def english_tokenizer():
    import sentencepiece

    tokenizer = sentencepiece.SentencePieceProcessor(os.path.join(ASSETS, "english_tokenizer.model"))
    assert tokenizer.vocab_size() == NUM_ENGLISH_TOKENS
    return tokenizer


@functools.lru_cache(None)
def syllable_ids():
    syllables = json.load(open(os.path.join(ASSETS, "syllables.json")))
    return {s: NUM_ENGLISH_TOKENS + i for i, s in enumerate(syllables)}


def pieces(text, normalized=False):
    """[("zh", syllable) | ("en", words) | ("mark", mark)]; pinyin is computed per mark-free Chinese clause."""
    text = text if normalized else normalize(text)
    out = []
    for match in RUNS.finditer(text):
        if match.group(1):
            out += [("zh", s) for s in to_pinyin(match.group(1))]
        elif match.group(2):
            out.append(("en", match.group(2).strip()))
        else:
            out += [("mark", c) for c in match.group(3)]
    return out


def encode_after_hanzi(tokenizer, english):
    """English text right after a Hanzi: its leading marks as the bare mark pieces, then the rest as usual."""
    num_marks = len(english) - len(english.lstrip(",.?!"))
    rest = english[num_marks:].strip()
    ids = [tokenizer.piece_to_id(c) for c in english[:num_marks]]
    return ids + (tokenizer.encode(rest, out_type=int) if rest else [])


def encode(text, normalized=False):
    """English words with their marks are encoded in one call, exactly as the English base model saw them."""
    tokenizer, syllables = english_tokenizer(), syllable_ids()
    ids, english = [], ""
    for kind, value in pieces(text, normalized) + [("zh", None)]:
        if kind == "zh":
            if english:
                if english[0] in ",.?!":
                    ids += encode_after_hanzi(tokenizer, english)
                else:
                    ids += tokenizer.encode(english, out_type=int)
                english = ""
            if value is not None:
                ids.append(syllables[value])
        elif kind == "en":
            english += (" " if english else "") + value
        else:
            english += value
    return ids
