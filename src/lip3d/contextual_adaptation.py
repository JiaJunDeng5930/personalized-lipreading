"""Finish local pronunciation calibration with complete-utterance supervision."""
from __future__ import annotations

from dataclasses import replace
import math

from .adaptation import AdaptationConfig, adapt_checkpoint


DEFAULT_WORD_CONFIG = AdaptationConfig(steps=2400, word_aux=True)
DEFAULT_SENTENCE_CONFIG = replace(DEFAULT_WORD_CONFIG, steps=300,
                                  learning_rate=0.0001, word_aux=False)


def adapt_contextual_checkpoint(base_state, rows, word_config=DEFAULT_WORD_CONFIG,
                               sentence_steps=DEFAULT_SENTENCE_CONFIG.steps,
                               sentence_learning_rate=DEFAULT_SENTENCE_CONFIG.learning_rate,
                               device='cpu'):
    # DEFENSE: invalid public second-stage settings must fail before the first training stage consumes time.
    if (sentence_steps < 0 or not math.isfinite(sentence_learning_rate)
            or sentence_learning_rate <= 0):
        raise ValueError('Invalid complete-utterance adaptation settings')

    stages = (
        ('word_ctc', replace(word_config, word_aux=True)),
        ('sentence_ctc', replace(word_config, steps=sentence_steps,
                                 learning_rate=sentence_learning_rate, word_aux=False)),
    )
    state = base_state
    reports = []
    for name, config in stages:
        state, stage_report = adapt_checkpoint(state, rows, config, device)
        reports.append(dict(name=name, **{key: stage_report[key] for key in (
            'config', 'updates', 'training_sequences', 'training_seconds', 'trace')}))

    # Both stages reuse the same recordings. Summing their reading budgets would
    # charge the user twice for one calibration session.
    report = {key: value for key, value in stage_report.items()
              if key not in {'config', 'trace', 'training_sequences'}}
    report.update(method='word_then_sentence_ctc', stages=reports,
                  updates=sum(stage['updates'] for stage in reports),
                  training_seconds=sum(stage['training_seconds'] for stage in reports))
    state['speaker_adaptation'] = {
        **{key: value for key, value in report.items() if key != 'stages'},
        'stages': [{key: value for key, value in stage.items() if key != 'trace'}
                   for stage in reports],
    }
    return state, report
