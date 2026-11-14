# ADR 0005: native CTC search and a reproducible ordinary LLM boundary

## Decision and reasons

The CPU experiment made Python prefix beam search and language-model input
processing substantial costs. Use Flashlight Text's existing CTC beam search,
then recompute each returned sequence's full CTC probability. This preserves
the meaning of exported probabilities while moving the search to a maintained
native implementation. On three saved real recordings the top 16 sequences
were unchanged; beam search fell from 0.7–0.9 seconds to 0.07–0.10 seconds.
The public acceptance test independently checks the exported sequence scores
against PyTorch CTCLoss.

A small ordinary LLM often interpreted ARPABET symbols as literal text. A
declared vocabulary can therefore supply pronunciation-dictionary word
proposals from the same posterior. These are optional, use Flashlight's
lexicon decoder without a sentence grammar or a language model, and carry
search scores rather than probability claims. The experiment's vocabulary
contains only words observed in training. A restricted-vocabulary experiment
does not establish open-vocabulary accuracy.

Keep a compact LLM request alongside the existing complete probability export.
The compact request contains complete alternative phone sequences and word
proposals; it does not independently combine phone-position maxima. Reducing
the request and using a small ordinary model made actual full-corpus language
evaluation practical on the available eight CPU cores and 8 GiB memory.
The original NPZ posterior remains available for rescoring and audit.

Use the public chat-completions protocol in addition to Ollama. A JSON schema,
fixed sampling settings, bounded request timeout, and bounded concurrency make
the chosen local-model experiment reproducible. Save the real request and raw
response without authentication headers. A missing or failed response remains
an error in corpus evaluation; request export alone is not language inference.

Bound the server's cross-request host prompt cache to 256 MiB with
`--cache-ram 256`. The b11960 binary's `--help` reports an 8192 MiB default,
equal to this environment's entire memory limit. During a long batch the cache
grew enough to cause memory pressure and sharply slower requests. The explicit
limit leaves memory for model weights, active contexts, and callers. This
resource setting preserves the model, prompt, and sampling configuration.

Select model pairs and the final text policy on validation recordings using the
same language model and request protocol. Freeze them before the held-out test
run. Phone error rate is an intermediate diagnostic, not the engineering goal.

## References

- [TorchAudio and Flashlight CTC decoding](https://pytorch.org/blog/fast-beam-search-decoding-in-pytorch-with-torchaudio-and-flashlight-text/)
- [Flashlight Text](https://github.com/flashlight/text)
- [Qwen3 model operation](https://qwen.readthedocs.io/en/stable/getting_started/quickstart.html)
