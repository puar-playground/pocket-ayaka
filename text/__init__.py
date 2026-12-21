"""Text frontend: normalize(text) -> canonical string, encode(text) -> token ids, chunk(text) -> pieces of about 10 s."""
from .chunks import chunk, seconds
from .normalize import normalize
from .tokenizer import NUM_ENGLISH_TOKENS, encode, pieces

NUM_TOKENS = 5507  # 4000 English pieces + 1507 tone-numbered Mandarin syllables
