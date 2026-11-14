"""Compact, auditable rendering for an interactive LLM. Never loads reference text."""
import argparse
from lip3d.common import read_jsonl
from lip3d.llm import SYSTEM_PROMPT

p = argparse.ArgumentParser()
p.add_argument('--payloads', required=True)
p.add_argument('--start', type=int, default=0)
p.add_argument('--count', type=int, default=3)
a = p.parse_args()
print(SYSTEM_PROMPT)
print('Application context: short English spoken commands; may contain isolated letters and spoken numbers. No fixed sentence template is provided.')
print('Presentation: numerical values rounded to 4 decimal places. All 16 sequences and all video frames are retained.')
for item in read_jsonl(a.payloads)[a.start:a.start+a.count]:
    print('\nSAMPLE', item['id'], 'retained_mass=', round(item['retained_sequence_probability_mass'], 6))
    print('JOINT PHONE SEQUENCES (conditional probability):')
    for c in item['candidates']:
        print(round(c['conditional_probability'],4), ' '.join(c['phones']))
    print('ALIGNED CANDIDATE-CONDITIONAL SLOTS:')
    for s in item['slots']:
        print(s['index'], 'insertion' if s['insertion'] else 'phone',
              ' '.join(f"{q['phone']}:{q['probability']:.4f}" for q in s['alternatives']))
    print('UNCONDITIONAL FRAME PROBABILITIES (blank; top5 phones; omitted mass):')
    for r in item['frame_evidence']:
        print(r['frame'], f"_:{r['blank']:.4f}",
              ' '.join(f"{q['phone']}:{q['probability']:.4f}" for q in r['phones']),
              f"other:{r['other_phone_mass']:.4f}")
