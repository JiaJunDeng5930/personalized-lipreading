# Select calibration readings under an explicit time budget

The product allows a new person to read selected text before using the recognizer.
The scarce resource is the person's time. Counting clips without counting their
durations and the time between prompts would overstate the available calibration
data. Every selected recording therefore consumes its declared duration plus a
separately declared allowance for displaying and reading the next prompt. The
allowance is an experimental assumption; collecting new video must measure actual
elapsed time as well.

We choose prompts from their known text before collecting their video. The
selector consumes only the selected candidate split, which prevents validation or
test transcripts from changing its choices. It does not inspect a person's unseen
query motion, reference words or predictions. Exact calibration/query sentence
overlap is excluded when constructing experiment splits.

Greedy phonetic selection is an established way to construct compact recording
scripts. [Gros et al., EUSIPCO 2022](https://eurasip.org/Proceedings/Eusipco/Eusipco2022/pdfs/0001136.pdf)
distinguish phonetic richness from matching a target distribution. [Nose et al.,
Interspeech 2015](https://www.isca-archive.org/interspeech_2015/nose15_interspeech.html)
also account for phonetic contexts rather than counting isolated phonemes alone.
For a short personal calibration session, our initial criterion rewards phonemes,
biphones and triphones, including transitions between words. The logarithm of
occurrence counts makes a first occurrence valuable while retaining diminishing
value for repetition. Equal total weight for each n-gram order avoids allowing the
large number of triphones to overwhelm individual phonemes. Each greedy step uses
gain per planned second. We retain a seeded random selection as the same-budget
experimental control.

This objective measures phonetic exposure, not recognition accuracy. Choosing
which selector to deploy requires adaptation on a development person and scoring
separate queries. A final person's test queries cannot choose the objective or its
parameters. The report lists phones that the candidate pool cannot provide; a
plan that covers every available phone must not imply coverage of the entire
39-phone recognizer inventory.

The public command is:

```bash
python scripts/select_calibration.py --manifest candidates.jsonl --output work/reading \
  --budget-seconds 180 --prompt-overhead-seconds 1 --profile grid
```

Each candidate JSONL row needs `id`, `split`, `text` and `duration_seconds`.
`split=calibration` is selected by default; `--split` explicitly chooses another
source partition. Other fields, including feature paths and known word boundaries,
are preserved. `manifest.jsonl` is directly usable by personal adaptation;
`reading.txt` is the ordered recording script; `selection.json` records time and
phonetic exposure. Set `--method random --seed 6143` for the control.
