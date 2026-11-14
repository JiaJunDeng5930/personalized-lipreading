"""IPA segment targets obtained from a fixed pronunciation resource."""
from __future__ import annotations

import csv
from functools import lru_cache
from importlib.resources import files
from io import StringIO
import unicodedata

from dragonmapper.transcriptions import pinyin_syllable_to_ipa


IPA_VERSION = 'ipa-segments-dragonmapper030-pypinyin055-v1'
IPA_POLICY = (
    'Broad IPA segments from a fixed Mandarin pronunciation dictionary; '
    'affricates and aspiration are single target segments; vowel transitions '
    'are successive segments. Tone and syllable boundaries are not predicted. '
    'Dictionary transcription is a label convention, not a narrow acoustic annotation.'
)


def segment_ipa(transcription):
    """Keep the affricates and attached diacritics in the resource atomic."""
    result = []
    i = 0
    while i < len(transcription):
        match = next((pair for pair in ('tɕ', 'ʈʂ', 'ts')
                      if transcription.startswith(pair, i)), None)
        if match:
            segment = match[0] + '\u0361' + match[1]
            i += 2
        else:
            segment = transcription[i]
            i += 1
        while i < len(transcription) and (transcription[i] == 'ʰ' or
                                          unicodedata.combining(transcription[i])):
            segment += transcription[i]
            i += 1
        result.append(segment)
    return result


@lru_cache(maxsize=512)
def syllable_phones(syllable):
    # Pinyin is only the key into the existing pronunciation dictionary. Model
    # classes are the resulting IPA segments, with no spelling or syllable IDs.
    transcription = pinyin_syllable_to_ipa(syllable.replace('v', 'ü'))
    return tuple(segment_ipa(transcription))


def reading_phones(reading):
    return [phone for syllable in reading for phone in syllable_phones(syllable['pinyin'])]


@lru_cache(maxsize=1)
def phone_symbols():
    # The alphabet is fixed by the installed, pinned resource, not by the words
    # a user reads or by any evaluation transcript.
    resource = files('dragonmapper').joinpath('data/transcriptions.csv').read_text()
    inventory = {phone for row in csv.DictReader(StringIO(resource))
                 for phone in segment_ipa(row['IPA'])}
    return ['<blank>'] + sorted(inventory)
