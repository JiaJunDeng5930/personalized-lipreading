"""Pronunciation targets with explicit unknown-word errors."""
import re
from functools import lru_cache
from itertools import product
import cmudict
ARPABET = 'AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split()
PHONE_SYMBOLS = ['<blank>'] + ARPABET
CHAR_SYMBOLS = ['<blank>', ' '] + list('abcdefghijklmnopqrstuvwxyz') + ["'"]
LETTER_PHONES = dict(zip('abcdefghijklmnopqrstuvwxyz', [s.split() for s in ['EY', 'B IY', 'S IY', 'D IY', 'IY', 'EH F', 'JH IY', 'EY CH', 'AY', 'JH EY', 'K EY', 'EH L', 'EH M', 'EH N', 'OW', 'P IY', 'K Y UW', 'AA R', 'EH S', 'T IY', 'Y UW', 'V IY', 'D AH B AH L Y UW', 'EH K S', 'W AY', 'Z IY']]))
NUMBER_WORDS = dict(zip('0123456789', 'zero one two three four five six seven eight nine'.split()))

def normalize_text(text):
    text = text.lower().replace('’', "'")
    for d, w in NUMBER_WORDS.items():
        text = re.sub(f'(?<!\\w){d}(?!\\w)', w, text)
    # Keep unsupported words/numbers so evaluation cannot silently erase errors.
    return ' '.join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text, flags=re.UNICODE))

@lru_cache(maxsize=1)
def dictionary():
    return cmudict.dict()

@lru_cache(maxsize=8192)
def pronunciations(word, profile='english'):
    if profile not in ('english', 'grid'):
        raise ValueError('Unknown pronunciation profile')
    if profile == 'grid' and word in LETTER_PHONES:
        return (tuple(LETTER_PHONES[word]),)
    raw = dictionary().get(word)
    if not raw:
        raise ValueError(f'Unknown pronunciation: {word!r}; add it explicitly, do not drop it')
    variants = []
    for seq in raw:
        clean = tuple((re.sub('\\d', '', p) for p in seq))
        if any((p not in ARPABET for p in clean)):
            raise ValueError(f'Unexpected phoneme {clean}')
        if clean not in variants:
            variants.append(clean)
    return tuple(variants)

def text_to_phones(text, profile='english'):
    return [p for w in normalize_text(text).split() for p in pronunciations(w, profile)[0]]

def pronunciation_variants(text, profile='english', max_variants=32):
    words = normalize_text(text).split()
    if not words:
        return [[]]
    result = []
    for parts in product(*(pronunciations(w, profile) for w in words)):
        result.append([p for part in parts for p in part])
        if len(result) >= max_variants:
            break
    return result

def encode_target(text, target='phoneme', profile='english'):
    symbols = PHONE_SYMBOLS if target == 'phoneme' else CHAR_SYMBOLS
    seq = text_to_phones(text, profile) if target == 'phoneme' else list(normalize_text(text))
    lookup = {s: i for i, s in enumerate(symbols)}
    return [lookup[s] for s in seq]
