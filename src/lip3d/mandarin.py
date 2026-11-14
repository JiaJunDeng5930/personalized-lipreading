"""Mandarin pronunciation units shared by calibration, training and decoding."""
from __future__ import annotations

from functools import lru_cache
import unicodedata

from pypinyin import Style, lazy_pinyin
from pypinyin.constants import PINYIN_DICT
from pypinyin.contrib.tone_convert import to_normal
from pypinyin.style._utils import get_finals, get_initials


UNITS = ('ipa', 'initial_final', 'syllable', 'tonal_syllable', 'arpabet_transfer_v1')
LABEL_VERSION = 'mandarin-pypinyin055-lexical-v1'


def label_version(unit):
    if unit == 'ipa':
        from .phone_units import IPA_VERSION
        return IPA_VERSION
    return LABEL_VERSION


def normalize_text(text):
    # DEFENSE: Chinese-LiPS transcripts contain U+200C format controls inside
    # otherwise spoken Chinese; these have no pronunciation or scored character.
    return ''.join(c for c in unicodedata.normalize('NFKC', text)
                   if not c.isspace() and unicodedata.category(c) != 'Cf'
                   and not unicodedata.category(c).startswith('P'))


def _parts(syllable):
    syllable = syllable.replace('v', 'ü')
    # Interjections such as 嗯 have syllabic consonants, not a vowel nucleus.
    if syllable in {'m', 'n', 'ng', 'hm', 'hng'}:
        return '', syllable
    initial = get_initials(syllable, strict=True)
    final = get_finals(syllable, strict=True).replace('ü', 'v')
    return initial, final


@lru_cache(maxsize=1)
def syllable_inventory():
    # The alphabet comes from the pinned pronunciation resource, never query text.
    values = {to_normal(p).replace('ü', 'v') for entry in PINYIN_DICT.values()
              for p in entry.split(',')}
    return tuple(sorted(s for s in values if _parts(s)[1]))


def pronunciation(text):
    normalized = normalize_text(text)
    # DEFENSE: externally supplied numerals/Latin words have multiple spoken forms;
    # silently deleting them changes the requested training transcript.
    if not normalized or any(not ('\u3400' <= c <= '\u9fff' or '\U00020000' <= c <= '\U0002ffff')
                             for c in normalized):
        raise ValueError('Pronunciation text must contain Chinese characters only; spell numbers and Latin words as spoken Chinese')
    tonal = lazy_pinyin(normalized, style=Style.TONE3, neutral_tone_with_five=True,
                       strict=True, errors=lambda value: [value])
    result = []
    for value in tonal:
        # DEFENSE: a rare character absent from the pronunciation dictionary remains
        # literal in pypinyin and cannot become a known speech target.
        if not value or value[-1] not in '12345':
            raise ValueError(f'No Mandarin pronunciation for {value!r}')
        syllable, tone = value[:-1].replace('ü', 'v'), int(value[-1])
        initial, final = _parts(syllable)
        # DEFENSE: dictionary extensions can contain a pronunciation unsupported
        # by the canonical initial/final parser.
        if not final:
            raise ValueError(f'No canonical final for {value!r}')
        result.append(dict(pinyin=syllable, tone=tone, initial=initial, final=final))
    return result


def text_tokens(text, unit='initial_final'):
    return pronunciation_tokens(pronunciation(text), unit)


def pronunciation_tokens(rows, unit='initial_final'):
    if unit == 'ipa':
        from .phone_units import reading_phones
        return reading_phones(rows)
    if unit == 'arpabet_transfer_v1':
        from .mandarin_phone_transfer import pronunciation_code
        return [token for row in rows for token in pronunciation_code(row['initial'], row['final'])]
    if unit == 'syllable':
        return [row['pinyin'] for row in rows]
    if unit == 'tonal_syllable':
        return [row['pinyin'] + str(row['tone']) for row in rows]
    if unit != 'initial_final':
        raise ValueError(f'Unknown Mandarin unit: {unit}')
    return [token for row in rows for token in
            ((['I:' + row['initial']] if row['initial'] else []) + ['F:' + row['final']])]


@lru_cache(maxsize=5)
def symbols(unit='initial_final'):
    if unit == 'ipa':
        from .phone_units import phone_symbols
        return phone_symbols()
    if unit == 'arpabet_transfer_v1':
        from .phones import PHONE_SYMBOLS
        return list(PHONE_SYMBOLS)
    syllables = syllable_inventory()
    if unit == 'initial_final':
        values = {token for s in syllables for i, f in [_parts(s)]
                  for token in ((['I:' + i] if i else []) + ['F:' + f])}
    elif unit == 'syllable':
        values = set(syllables)
    elif unit == 'tonal_syllable':
        values = {s + str(t) for s in syllables for t in range(1, 6)}
    else:
        raise ValueError(f'Unknown Mandarin unit: {unit}')
    return ['<blank>'] + sorted(values)


def labels(text, unit):
    rows = pronunciation(text)
    if unit == 'ipa':
        from .phone_units import IPA_POLICY
        tokens = pronunciation_tokens(rows, unit)
        return dict(normalized_text=normalize_text(text), unit=unit,
                    label_version=label_version(unit), tokens=tokens,
                    ipa=' '.join(tokens), pronunciation_policy=IPA_POLICY)
    result = dict(normalized_text=normalize_text(text), unit=unit,
                label_version=LABEL_VERSION, tokens=text_tokens(text, unit),
                pinyin=[row['pinyin'] for row in rows],
                pinyin_tone3=[row['pinyin'] + str(row['tone']) for row in rows],
                tone_policy=('lexical dictionary tone; no acoustic sandhi annotation'
                             if unit == 'tonal_syllable' else
                             'tone is unobserved; no visual tone claim'))
    if unit == 'arpabet_transfer_v1':
        from .mandarin_phone_transfer import POLICY
        result['pronunciation_policy'] = POLICY
    return result


def syllable_tokens(syllable, unit):
    if unit == 'arpabet_transfer_v1':
        from .mandarin_phone_transfer import pronunciation_code
        return pronunciation_code(*_parts(syllable))
    if unit != 'initial_final':
        return [syllable]
    initial, final = _parts(syllable)
    return (['I:' + initial] if initial else []) + ['F:' + final]


def tokens_to_pinyin(tokens, unit):
    if unit == 'ipa':
        return None
    if unit == 'arpabet_transfer_v1':
        # Transfer codes are not invertible Pinyin, and an unconstrained greedy
        # path has no syllable boundaries. Its raw tokens remain in the payload.
        return None
    if unit != 'initial_final':
        return list(tokens)
    lookup = {_parts(s): s for s in syllable_inventory()}
    result, initial = [], ''
    for token in tokens:
        if token.startswith('I:'):
            if initial:
                result.append(initial + '?')
            initial = token[2:]
        else:
            final = token.removeprefix('F:')
            # A greedy CTC path can be incomplete. Preserve the uncombined evidence
            # instead of inventing a syllable or erasing an orphan initial.
            result.append(lookup.get((initial, final), f'{initial}+{final}'))
            initial = ''
    if initial:
        result.append(initial + '?')
    return result


class PronunciationDecoder:
    """Unconstrained IPA CTC, with historical syllable decoding for old experiments."""
    def __init__(self, unit, alphabet, beam=64):
        self.unit, self.alphabet, self.beam = unit, alphabet, beam
        # A complete-syllable alphabet already enforces legal syllables. Adding
        # one-token lexicon entries caused measured minute-scale Mandarin decoding.
        if unit not in {'initial_final', 'arpabet_transfer_v1'}:
            return
        from flashlight.lib.text.decoder import (CriterionType, LexiconDecoder,
            LexiconDecoderOptions, SmearingMode, Trie, ZeroLM)
        from flashlight.lib.text.dictionary import create_word_dict
        if unit == 'arpabet_transfer_v1':
            from .mandarin_phone_transfer import inventory_groups
            self.options = {names[0]: names for names in inventory_groups().values()}
            syllables = tuple(self.options)
        else:
            syllables = syllable_inventory()
        self.lookup = {s: i for i, s in enumerate(alphabet)}
        entries = {s: [syllable_tokens(s, unit)] for s in syllables}
        self.words = create_word_dict(dict(entries, **{'<unk>': []}))
        silence = len(alphabet)
        trie = Trie(silence + 1, silence)
        for syllable in syllables:
            trie.insert([self.lookup[t] for t in syllable_tokens(syllable, unit)],
                        self.words.get_index(syllable), 0.0)
        trie.smear(SmearingMode.MAX)
        self.language_model = ZeroLM()
        options = LexiconDecoderOptions(beam_size=beam, beam_size_token=len(alphabet),
            beam_threshold=100.0, lm_weight=0.0, word_score=0.0, unk_score=-float('inf'),
            sil_score=0.0, log_add=True, criterion_type=CriterionType.CTC)
        self.decoder = LexiconDecoder(options, trie, self.language_model, silence,
                                      0, self.words.get_index('<unk>'), [], False)

    def decode(self, log_probs, top_n=8):
        import numpy as np
        from .ctc import _sequence_logprobs, prefix_beam_search
        if self.unit not in {'initial_final', 'arpabet_transfer_v1'}:
            candidates = []
            for hypothesis in prefix_beam_search(log_probs, self.beam, top_n):
                tokens = [self.alphabet[t] for t in hypothesis.tokens]
                display = {'ipa': ' '.join(tokens)} if self.unit == 'ipa' else {'pinyin': tokens}
                candidates.append(dict(tokens=tokens, log_probability=hypothesis.log_probability,
                                       **display))
        else:
            emissions = np.ascontiguousarray(np.pad(log_probs, ((0, 0), (0, 1)),
                                                   constant_values=-np.inf), dtype=np.float32)
            proposed = {}
            for hypothesis in self.decoder.decode(emissions.ctypes.data, *emissions.shape):
                syllables = tuple(self.words.get_entry(i) for i in hypothesis.words if i >= 0)
                if syllables:
                    tokens = tuple(t for s in syllables for t in syllable_tokens(s, self.unit))
                    proposed[syllables] = tokens
            # DEFENSE: a blank-only posterior can yield no completed legal syllable;
            # publish the empty hypothesis so deletion errors remain scoreable.
            if not proposed:
                proposed[()] = ()
            if self.unit == 'arpabet_transfer_v1':
                # Alias spellings and alternative syllable segmentations are
                # the same CTC code event. Counting each as separate probability
                # would inflate retained mass and invent evidence for a spelling.
                grouped = {}
                for syllables, tokens in sorted(proposed.items()):
                    grouped.setdefault(tokens, []).append([self.options[s] for s in syllables])
                scores = _sequence_logprobs(log_probs,
                    [[self.lookup[t] for t in tokens] for tokens in grouped])
                candidates = [dict(pinyin=[options[0] for options in paths[0]],
                    pinyin_options=paths[0], alternative_segmentations=paths[1:],
                    tokens=list(tokens), log_probability=float(score),
                    spelling_selection='first spelling for display only; alternatives have equal visual evidence')
                    for (tokens, paths), score in zip(grouped.items(), scores)]
            else:
                sequences = [[self.lookup[t] for t in tokens] for tokens in proposed.values()]
                scores = _sequence_logprobs(log_probs, sequences)
                candidates = [dict(pinyin=list(s), tokens=list(tokens), log_probability=float(score))
                              for (s, tokens), score in zip(proposed.items(), scores)]
        candidates.sort(key=lambda c: (-c['log_probability'],
                                       c['tokens'] if self.unit == 'ipa' else c['pinyin']))
        candidates = candidates[:top_n]
        normalizer = float(np.logaddexp.reduce([c['log_probability'] for c in candidates]))
        for candidate in candidates:
            candidate['conditional_probability'] = float(np.exp(candidate['log_probability'] - normalizer))
        return candidates, float(np.exp(normalizer))
