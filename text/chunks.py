"""chunk(text, limit): cut a long text into pieces that the model reads well in one pass (about 10 s at most).

Cuts at . ? ! first, then at commas, then between words; short sentences are joined up to the limit.
"""
import re

from .chinese import word_ends
from .normalize import normalize

# seconds per Hanzi, English letter, English word and inner mark (least-squares fit on the training data)
SECONDS_PER = (0.185, 0.048, 0.068, 0.57)


def seconds(text):
    """Estimated reading time of a normalized text."""
    counts = (len(re.findall(r"[\u4e00-\u9fff]", text)), len(re.findall(r"[A-Za-z]", text)),
              len(re.findall(r"[A-Za-z][A-Za-z'\-]*", text)), len(re.findall(r"[,.?!]", text[:-1])))
    return sum(w * n for w, n in zip(SECONDS_PER, counts))


def join(a, b):
    """No space before a Hanzi, one space otherwise."""
    return a + ("" if not a or (b and re.match(r"[\u4e00-\u9fff]", b)) else " ") + b


def pack(parts, limit):
    """Join neighbouring parts while the result stays within the limit."""
    packed = []
    for part in parts:
        if packed and seconds(join(packed[-1], part)) <= limit:
            packed[-1] = join(packed[-1], part)
        else:
            packed.append(part)
    return packed


def words(text):
    """Chinese words (from the segmentation) and space-separated English words."""
    out = []
    for match in re.finditer(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff\s]+", text):
        run = match.group(0)
        if re.match(r"[\u4e00-\u9fff]", run):
            ends = [0] + word_ends(run)
            out += [run[a:b] for a, b in zip(ends, ends[1:])]
        else:
            out.append(run)
    return out


SENTENCE_END = r"(?<=[?!])\s*|(?<=\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bMrs\.)(?<!\bSt\.)\s*"


def chunk(text, limit=10.0):
    """[(normalized piece, the mark it ends with)]"""
    parts = []
    for sentence in re.split(SENTENCE_END, normalize(text)):
        if not sentence:
            continue
        if seconds(sentence) <= limit:
            parts.append(sentence)
            continue
        for clause in pack([c for c in re.split(r"(?<=,)\s*", sentence) if c], limit):
            parts += [clause] if seconds(clause) <= limit else pack(words(clause), limit)
    pieces = []
    for part in pack(parts, limit):
        end = part[-1] if part[-1] in ",.?!" else ""
        part = normalize(part)
        if part:
            pieces.append((part, end))
    return pieces
