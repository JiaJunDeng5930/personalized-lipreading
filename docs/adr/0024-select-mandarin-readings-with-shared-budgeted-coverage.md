# Select Mandarin readings under the same recording budget

The target is a recognizer that becomes useful after a short personal reading
session. A language's inventory and the time actually supplied by the person
are distinct constraints: counting Chinese characters or video files does not
measure that time. This experiment uses a 300-second cap, including one second
per prompt. That is an experimental choice within the requested few minutes,
not a user-specified constant.

Mandarin sentence selection for adaptation has explicitly considered both
phonetic coverage and repeated exposure to frequent units since
[Shen et al. (1999)](https://scholars.lib.ntu.edu.tw/server/api/core/bitstreams/56e7941e-2c83-41d9-933b-a084872e144c/content).
[Gros et al. (2022)](https://eurasip.org/Proceedings/Eusipco/Eusipco2022/pdfs/0001136.pdf)
distinguish a rich inventory from matching a natural usage distribution. Neither
property alone establishes lower recognition error.

The existing English reading selector already accounts for a recording and
prompt budget, deterministic selection, and diminishing gains from repeated
phonetic contexts. We retain that mechanism and extract its language-independent
unit-selection operation. The Mandarin adapter supplies the exact initial/final
labels used by the recognizer. This prevents a separate pronunciation inventory
or budget algorithm from drifting away from training.

The initial candidate rewards individual initial/final units and contiguous
pairs and triples. Each group contributes equally after normalizing by the
number of available types; each occurrence has logarithmically diminishing
value. The greedy choice maximizes additional value per declared second.
Lexical tone counts are reported separately. The no-tone recognizer does not
pretend those tones were observed in facial geometry. Phrase pronunciation and
polyphonic-character choices come from the shared Mandarin front end.

Selection sees only one person's predeclared candidate partition. Query text,
query geometry, and query errors cannot change a prompt plan. Whole recordings
are selected; the budget does not omit inconvenient frames. A seeded random
plan with the same cap is the control. A developer chooses between strategies
using recognition on separate development queries before freezing a final test.
Coverage statistics are supporting evidence, not an accuracy claim.

The first Mandarin recognition experiments failed before they provided a useful
base for comparing selection strategies. We therefore retain both frozen prompt
plans without promoting coverage as more accurate. Spending additional training
on a weak recognizer would not resolve the more consequential failure in motion
recognition. The selector's implementation and budget acceptance can still be
delivered independently of that unestablished performance claim.

Existing clips let us perform a reproducible offline calibration experiment.
They do not establish how long a new user will take to read the script, the
error of an automatically aligned new recording, or the final 5% target. Those
require the full video-to-text evaluation.
