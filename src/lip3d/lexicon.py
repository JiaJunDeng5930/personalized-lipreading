"""Optional vocabulary-constrained word proposals from the complete phone posterior."""
from pathlib import Path

import numpy as np
from flashlight.lib.text.decoder import (
    CriterionType, LexiconDecoder, LexiconDecoderOptions, SmearingMode, Trie, ZeroLM,
)
from flashlight.lib.text.dictionary import create_word_dict

from .phones import normalize_text, pronunciation_variants


class WordDecoder:
    def __init__(self, lexicon, symbols, profile, beam=256, word_score=-1.0):
        words = sorted({normalize_text(line) for line in Path(lexicon).read_text().splitlines() if line.strip()})
        # DEFENSE: an empty or multiword vocabulary would change the promised word-level search.
        if not words or any(len(word.split()) != 1 for word in words):
            raise ValueError('Lexicon requires one nonempty word per line')
        pronunciations = {word: pronunciation_variants(word, profile, 32) for word in words}
        self.words = create_word_dict(dict(pronunciations, **{'<unk>': []}))
        lookup = {symbol: i for i, symbol in enumerate(symbols)}
        silence = len(symbols)
        trie = Trie(silence + 1, silence)
        for word, variants in pronunciations.items():
            for phones in variants:
                trie.insert([lookup[phone] for phone in phones], self.words.get_index(word), 0.0)
        trie.smear(SmearingMode.MAX)
        options = LexiconDecoderOptions(
            beam_size=beam, beam_size_token=len(symbols), beam_threshold=100.0,
            lm_weight=0.0, word_score=word_score, unk_score=-float('inf'),
            sil_score=0.0, log_add=True, criterion_type=CriterionType.CTC,
        )
        self.language_model = ZeroLM()
        self.decoder = LexiconDecoder(
            options, trie, self.language_model, silence, 0,
            self.words.get_index('<unk>'), [], False,
        )
        self.word_score = word_score

    def decode(self, log_probs, top_n=8):
        # The recognizer has CTC blank but no separate silence phoneme. A
        # zero-probability extra symbol satisfies Flashlight's silence interface.
        emissions = np.ascontiguousarray(
            np.pad(log_probs, ((0, 0), (0, 1)), constant_values=-np.inf), dtype=np.float32,
        )
        hypotheses = self.decoder.decode(emissions.ctypes.data, *emissions.shape)
        candidates = []
        seen = set()
        for hypothesis in hypotheses:
            text = ' '.join(self.words.get_entry(i) for i in hypothesis.words if i >= 0)
            if text and text not in seen:
                candidates.append(dict(text=text, search_score=hypothesis.score))
                seen.add(text)
                if len(candidates) == top_n:
                    break
        return candidates
