# Nepali Romanizer

Convert devanagari nepali into casual romanized nepali in a style people actually use on social media.

Everything runs on CPU using only the Python standard library (`Python >= 3.10`). The bundled C10 model is stored in a compact, pickle-free `.nrm` file (3.49 MB) that loads in about 0.55 seconds.

## Motivation

Currently available romanizers use hard-coded rules to map characters one-to-one, which produces stiff spellings and breaks on English loanwords written in Devanagari (like turning `अफिसबाट` into `aphisabaata` instead of `office bata`).

We take a statistical approach of learning romanization patterns from data directly. Our model is trained on 19,205 paired sentences of roman <-> devanagari from [LipiMix](https://arxiv.org/abs/2611.41692), plus [~4,000 unlabeled Romanized Nepali social comments](nepali_romanizer/data/lipimix/unlabeled_comments_translated.csv) augmented with DeepSeek by converting them to Devanagari and using the reverse pairs as additional training data, combined with [NepType](https://github.com/anuphunt/nep-type) and CMUdict lexicons for English loanwords.

| Devanagari | [uroman](https://pypi.org/project/uroman/) | [nepali-roman](https://pypi.org/project/nepali-roman/) | Ours (nepali-romanizer) |
| --- | --- | --- | --- |
| `यो मन त मेरो नेपाली हो।` | `yo man ta mero nepaalii ho.` | `y0 mana ta mer0 nepaali h0.` | `yo man ta mero nepali ho.` |
| `रेशम फिरिरी।` | `resham phiririi.` | `resama phiriri.` | `resham firiri.` |
| `यो फोटो कस्तो लाग्यो?` | `yo photto kasto laagyo?` | `y0 ph0t0 kast0 laagy0?` | `yo photo kasto lagyo?` |

Evaluated on the strictly held-out [LipiMix](https://arxiv.org/abs/2611.41692) split (1,000 sentences, disjoint from training):

| Model | Raw CER | No-space CER | Exact word match | Throughput |
| --- | --- | --- | --- | --- |
| **nepali-romanizer** | **6.34%** | **5.04%** | **82.05%** (1,801 / 2,195) | ~7,050 w/s warm (~2,500 cold) |
| [uroman](https://pypi.org/project/uroman/) (`lcode="nep"`) | 22.41% | 25.23% | 37.29% (588 / 1,577) | ~4,980 w/s |
| [nepali-roman](https://pypi.org/project/nepali-roman/) | 22.36% | 24.64% | 35.51% (560 / 1,577) | ~8,300 w/s |

This is useful to prepare synthetic pretraining data and augmented devanagari for nepali LLMs.

## Usage

Install directly from GitHub with `uv` or `pip`:

```bash
uv add git+https://github.com/amitness/nepali-romanizer
# or
pip install git+https://github.com/amitness/nepali-romanizer
```

For most use cases, `romanize` is all you need. It loads and caches the default model on the first call.

```python
from nepali_romanizer import romanize

romanize("आज मौसम राम्रो छ।")
# 'aaja mausam ramro chha.'
```

To romanize a batch of sentences, you can pass them as a list:

```python
romanize(["नेपाल", "आज"])
# ['nepal', 'aaja']
```

To get multiple natural spelling variations, pass `n`. Results are deduplicated by default.

```python
romanize("यो किताब धेरै राम्रो छ।", n=3)
```

> [  
> 'yo **kitaab** dherai ramro **chha**.',  
> 'yo kitaab dherai ramro **cha**.',  
> 'yo **kitab** dherai ramro chha.',  
> ]

Add `return_scores=True` if you also want softmax-normalized probabilities over the beam.

```python
romanize("कलेजबाट घर फर्किएँ।", n=3, return_scores=True)
```

> [  
> ('**college bata** ghar **farkiye**.', 0.29),  
> ('**collegebata** ghar farkiye.', 0.22),  
> ('college bata ghar **pharkiye**.', 0.17),  
> ]

To inspect how confident the decoder is on each word, use `romanize_with_confidence`. This is useful when you want to flag uncertain or out-of-vocabulary words downstream.

```python
from nepali_romanizer import romanize_with_confidence

result = romanize_with_confidence("मेरो फ्रेन्डसँग आज अफिसबाट घर गयौँ।")

result.text          # 'mero friend sanga aaja office bata ghar gayau.'
result.confidence    # 0.4753
result.min_word_conf # 0.3392

for w in result.words:
    print(f"{w.dev} -> {w.rom} (conf={w.conf}, posterior={w.posterior})")
```

If you want to load a custom `.nrm` model file, create a `Romanizer` instance and call it directly like a function.

```python
from nepali_romanizer import Romanizer

r = Romanizer("path/to/custom.nrm")
r("नेपालको राजधानी काठमाडौं हो।")
```

## Architecture

Under the hood, the C10 pipeline uses classical statistical NLP rather than neural networks. Given a Devanagari sentence like `मेरो फ्रेन्डसँग आज अफिसबाट घर गयौँ।`, it runs through four stages:

1. **Normalization and Tokenization:** Normalizes Devanagari to clean NFC form, strips invisible joiners, fixes broken Nepali font sequences (like `ाे` -> `ो`), and splits the text into Devanagari words, digits (`०-९` -> `0-9`), danda (`।` -> `.`), and passthrough punctuation.
2. **Candidate Lattice Generation:** Builds a small set of candidate spellings for each Devanagari word from three sources:
   - *5-gram Joint-Multigram WFST:* learns character-chunk mappings from EM-aligned Nepali word pairs with Witten-Bell smoothing, then beam-decodes the top-K spellings.
   - *English Loanword Resolver:* matches Devanagari spellings against NepType and CMUdict lexicons using exact canonical lookup and a consonant-skeleton fuzzy fallback. For inflected loanwords like `अफिसबाट`, it peels the nominal suffix (`बाट` -> `bata`), resolves the stem (`अफिस` -> `office`), and reattaches the suffix (`office bata`).
   - *Learned Code-Mix Lexicon:* adds frequent English and code-mixed pairs seen during training without polluting the pure Nepali WFST.
3. **Trigram Viterbi / N-best Decoding:** Searches over the word lattices to pick the most natural sequence in context, scoring transitions with an interpolated Kneser-Ney trigram language model trained on Romanized Nepali sentences. When `n` is passed, beam N-best search keeps distinct full paths alive and returns deduplicated top-N variations.
4. **Detokenization (and Confidence Scoring):** Reassembles the chosen Romanized words with the original spacing, converted ASCII digits, and punctuation. When confidence is requested, it blends each word's length-normalized WFST score, lattice posterior, and language model fluency into per-word and sentence-level confidence scores.

### Project Structure

```text
nepali-romanizer/
├── nepali_romanizer/
│   ├── __init__.py          # Public API exports
│   ├── romanizer.py         # High-level Romanizer class and cached helpers
│   ├── config.py            # ModelConfig dataclass
│   ├── text.py              # Devanagari NFC normalization, tokenization, edit distance
│   ├── morphology.py        # Layered Nepali nominal suffix peeling
│   ├── loanwords.py         # Two-tier English loanword resolver and lexicon loaders
│   ├── aligner.py           # Unsupervised EM character aligner and bootstrapper
│   ├── wfst.py              # 5-gram Joint-Multigram WFST with Witten-Bell backoff
│   ├── lm.py                # Interpolated Kneser-Ney trigram language model
│   ├── decoder.py           # Candidate lattice, Viterbi / N-best beam decoder, confidence
│   ├── serialization.py     # Versioned NRM1 (zlib + JSON) model serialization
│   ├── training.py          # Training and held-out evaluation pipeline
│   ├── cli.py               # Command-line interface
│   └── data/
│       ├── romanizer_20261227.nrm
│       ├── c10_config.json
│       ├── lipimix/         # Training corpora (excluded from wheel)
│       ├── neptype/         # Runtime loanword lexicons
│       └── licenses/        # Third-party license and attribution notices
├── tests/                   # Pytest unit, serialization, parity, and CLI tests
├── train_romanizer.py       # CLI wrapper to retrain the C10 model
└── pyproject.toml
```

## Retraining

You can retrain the C10 model in about 10 seconds (after the initial LipiMix download and cache):

```bash
python3 train_romanizer.py
```

On the first run, `train_romanizer.py` downloads `Parallel_orginal.csv` from a pinned commit (`2cb5a44`) of [oceangiri23/Transliteration](https://github.com/oceangiri23/Transliteration), bootstraps word pairs, and caches both under `nepali_romanizer/data/lipimix/`. Subsequent runs reuse the local cache, overwrite `nepali_romanizer/data/romanizer_20261227.nrm` and `nepali_romanizer/data/c10_config.json`, and run the LipiMix held-out evaluation.

You can pass a custom JSON config or output path, or skip evaluation with `--no-eval`:

```bash
python3 train_romanizer.py \
  --config nepali_romanizer/data/c10_config.json \
  --output nepali_romanizer/data/romanizer_20261227.nrm \
  --no-eval
```

## Testing

Run the test suite with `pytest`:

```bash
uv run pytest
# or inside an activated environment with pytest installed:
pytest
```

## Data and Licenses

The bundled model and lexicons are built from [LipiMix](https://github.com/oceangiri23/Transliteration), [NepType](https://github.com/anuphunt/nep-type) ([MIT / notices](nepali_romanizer/data/licenses/NEPTYPE_THIRD_PARTY_NOTICES.md)), [SCOWL](http://wordlist.aspell.net/) ([license](nepali_romanizer/data/licenses/SCOWL-COPYRIGHT.txt)), [Google Books Ngram / gwordlist](https://github.com/hackerb9/gwordlist) ([CC BY 3.0](nepali_romanizer/data/licenses/GWORDLIST-ATTRIBUTION.txt)), [Nepali Wikipedia](https://ne.wikipedia.org) ([CC BY-SA 4.0](nepali_romanizer/data/licenses/WIKIPEDIA-NE-ATTRIBUTION.txt)), and [CMUdict](nepali_romanizer/data/licenses/CMUDICT-LICENSE.txt). Full notices are bundled under `nepali_romanizer/data/licenses/`.
