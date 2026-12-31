# Attentify

[Model traces](https://danlikendy.github.io/attentify-project/) · [Transformer implementation](app/core/transformer.py) · [Tests](tests)

Can a future token change a past prediction? The [model traces](https://danlikendy.github.io/attentify-project/) compare two runs of the local inspector, changing only the final target ID. The first two decoder rows stay fixed. A second test appends a masked source key. Run `python -m scripts.trace` from the repository root to regenerate the tables with your installed PyTorch version.

## Optional scalar example

What can an attention weight tell you about the output? Hold the weights fixed at one third each. With values (−2, 1, 4) the output is 1. Replace 4 with −2 and it falls to −1. Mask the last key and both cases give −0.5.

The [scalar lab](https://danlikendy.github.io/attentify-project/lab.html) lets you change those inputs. The local inspector runs a small PyTorch encoder–decoder and exposes the actual attention matrices. Its weights are randomly initialized with seed 42. The examples measure information flow and numerical agreement. They provide no evidence of translation quality or causal attribution.

## Inspect both heads

Use Python 3.12 in a virtual environment.

```sh
git clone https://github.com/danlikendy/attentify-project.git
cd attentify-project
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

Open [the inspector](http://127.0.0.1:8000/), [the study](http://127.0.0.1:8000/study) or [the API reference](http://127.0.0.1:8000/docs). Docker users can run `docker compose up --build` from the repository root.

```sh
curl -s http://127.0.0.1:8000/api/attention \
  -H 'Content-Type: application/json' \
  -d '{"source":[2,4,3,0],"target":[2,5,3]}'
```

Each sequence accepts 1–32 integer IDs in the range 0–31. Zero marks padding. The inspector uses one layer per stack, two heads, model width 16 and evaluation mode. Each result has axes **head × query × key**.

| Matrix | Shape for this input | What to check |
| --- | --- | --- |
| Encoder | 2 × 4 × 4 | The fourth key receives zero weight |
| Causal decoder | 2 × 3 × 3 | Entries above the diagonal are zero |
| Cross-attention | 2 × 3 × 4 | Removing the final source zero preserves the first three columns within tolerance |

Padding masks suppress keys. A padded query may still produce a row. A row with no visible keys returns zero weights and zero weighted values before the output projection and residual connection.

## Reproduce the checks

```sh
python -m pytest -q
# Optional browser parity check with Node.js
PYTHONPATH=. python tests/reference.py | node tests/compare.mjs
```

- Move the same example between batch slots. Its logits must remain unchanged within tolerance.
- Append source padding or replace a future target token. Check all output positions for the first intervention and only the unchanged prefix for the second.
- Compare masked attention against PyTorch's scaled dot-product attention. Test fully masked rows and gradients separately.
- Compare the JavaScript weights and scalar output with the PyTorch implementation for 96 combinations of dimensions, masks, scores and values. Absolute tolerance is 1e−10 in double precision.
- Run a synthetic training step and reload the checkpoint. This checks the training path without estimating generalization.

## Migration to 0.2

The local API now accepts token IDs as JSON. The previous translation, summarization, text processing and vocabulary upload routes have been retired. The inspector needs no database, uploaded files or pretrained checkpoint. GitHub Pages displays saved traces and runs the optional scalar example in the browser.

[Training utilities](app/core/trainer.py) remain available for local experiments. Save vocabularies as JSON and use matching token mappings when restoring a checkpoint. Legacy pickled vocabularies and checkpoints containing Python objects are unsupported. Rebuild them from trusted training data. Positional encoding and padding behavior changed, so prior runs require re-evaluation.

## Reference

Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.2.1. The project implements scaled dot-product attention. Its small examples and warmup–cosine training schedule do not reproduce the paper's translation experiments.

