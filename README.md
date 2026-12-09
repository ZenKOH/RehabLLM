# RehabLLM

**A small decoder-only language model for rehabilitation and rehabilitation robotics, built from scratch in PyTorch.**

RehabLLM is an educational/research project: a compact GPT-style model whose core attention, Transformer blocks, training loop and generation code are implemented directly rather than imported as a ready-made GPT architecture.

> **Status: v0.5.0 RehabEvidence (research-only; no new trained model).** The local evidence workbench now supports review metadata, structured human claim annotations, exact citation/quote resolution, scoped disagreement flags and document-level retrieval benchmarks. See [RehabEvidence runbook](docs/V0.5.0_REHABEVIDENCE.md). The preceding v0.4.2 research-integrity update follows. See [the integrity runbook](docs/V0.4.2_INTEGRITY.md) for benchmark freezing, exposure audits, tokenizer binding and source-review metadata. Legacy checkpoints remain exploratory. The preceding v0.4.1 reliability update follows. The v0.4 training pipeline now has strict instruction-length checks, prompt-group split isolation, EOS-aware inference and reproducible comparisons. An experimental CPU evidence index is available. The documented trained baseline remains v0.3; this update does not report new model-performance results.

## Start with the improved workflow

Use the [v0.4 notebook](notebooks/RehabLLM_v04_Clean_Enrich_SFT.ipynb) for CPU data preparation, an instruction-data audit, the GPU readiness gate, training, then matched baseline/domain/SFT evaluation. It keeps the original v0.3 tokenizer and existing corpus caches. See the [v0.4.1 changes and run guide](docs/V0.4.1_RELIABILITY.md).

To search your own provenance-complete PMC evidence **without a GPU, checkpoint or paid API**:

```bash
PYTHONPATH=src python scripts/evidence.py build \
  --input data/raw/pmc_robotics_v04.jsonl
PYTHONPATH=src python scripts/evidence.py search \
  --query "stroke upper limb robotics" --out reports/evidence_packet.json
```

Build the input with the existing PMC fetcher, or provide licensed JSONL records following the [evidence-index contract](docs/EVIDENCE_RETRIEVAL.md). Search returns original passages, source metadata and stable citation identifiers. It does not generate a medical answer. No research papers, trained weights or search index are bundled.

## Why rehabilitation?

Rehabilitation is a broad health strategy focused on optimising functioning and reducing disability. The domain spans neurological, musculoskeletal, cardiopulmonary, developmental and other conditions, while rehabilitation robotics adds exoskeletons, end-effector robots, powered gait systems, upper-limb/hand devices, FES, sensing, BCIs and related technologies.

This project is intentionally designed **not** to assume that more technology is automatically better rehabilitation. Evidence and guidelines can conflict by population, device, outcome, dose and comparator. Evaluation therefore includes uncertainty, clinical-context and guideline-conflict checks.

## Model architecture

The default `small.yaml` configuration is a 17,437,440-parameter model:

- 8,000-token SentencePiece vocabulary
- 512-token context
- 8 Transformer layers
- 6 attention heads
- 384-dimensional embeddings
- 1,536-dimensional feed-forward layer
- decoder-only causal Transformer
- tied token/output embeddings
- pre-LayerNorm residual blocks
- AdamW + warm-up + cosine decay
- mixed-precision training on CUDA

The `tiny.yaml` configuration has 5,263,872 parameters and is intended for CPU/smoke testing.

## v0.2 data pipeline

```text
PMC discovery
  ↓
OAI-PMH article-level rights verification
  ↓
BioC full-text retrieval
  ↓
quality filters
  ↓
exact SHA-256 deduplication
  ↓
5-word-shingle MinHash/LSH near-deduplication
  ↓
document-level deterministic train/val/test split
  ↓
SentencePiece trained on train only
  ↓
train.bin / val.bin / test.bin
  ↓
training run manifest + held-out evaluation
```

See `docs/V0.2_DATA_PIPELINE.md` for the design rationale.

## Repository layout

```text
.
├── configs/
│   ├── curation.yaml
│   ├── tiny.yaml
│   └── small.yaml
├── data/
│   ├── eval_prompts.jsonl
│   ├── raw/
│   ├── curated/
│   └── processed/
├── docs/
│   ├── CORPUS_STRATEGY.md
│   ├── EVALUATION.md
│   ├── RESEARCH_BASELINE.md
│   ├── SAFETY.md
│   └── V0.2_DATA_PIPELINE.md
├── scripts/
│   ├── curate_corpus.py
│   ├── evaluate_model.py
│   ├── fetch_pmc.py
│   ├── generate_text.py
│   ├── prepare_data.py
│   ├── train_model.py
│   └── train_tokenizer.py
├── src/rehab_minillm/
│   ├── attention.py
│   ├── config.py
│   ├── corpus.py
│   ├── curation.py
│   ├── data.py
│   ├── evaluate.py
│   ├── experiment.py
│   ├── generate.py
│   ├── model.py
│   ├── tokenizer.py
│   ├── train.py
│   └── transformer.py
├── tests/
├── MODEL_CARD.md
└── pyproject.toml
```

## v0.4: clean, enrich, then teach answer behaviour

The first substantial v0.3 run completed successfully but generated scientific-paper continuation rather than a direct answer. The observed corpus was heavily weighted toward core rehabilitation and contained only 32 robotics documents. v0.4 is designed around that failure mode.

New v0.4 components include:

- `scripts/autopsy_corpus.py` — measure boilerplate/markup contamination and domain mix;
- `src/rehab_minillm/cleaning.py` — remove publishing boilerplate and section artefacts;
- `fetch_pmc.py --profile robotics` — targeted permissively licensed PMC enrichment;
- `scripts/build_v04_corpus.py` — clean, deduplicate and select toward a rehabilitation/robotics/neurotechnology mix;
- `train_model.py --init-checkpoint` — load v0.3 model weights but start a fresh optimiser for continued domain pretraining;
- `scripts/prepare_instructions.py` + `scripts/train_sft.py` — supervised instruction tuning with prompt-token loss masking;
- `scripts/chat_sft.py` — test direct instruction-style answers;
- `scripts/assess_v04_readiness.py` — explicit GPU go/no-go gate based on corpus size, domain mix, split sizes and cleaning statistics.
- `scripts/audit_instructions.py` — CPU preflight for complete, in-window answers and isolated train/validation prompts;
- `scripts/compare_evaluations.py` — matched comparisons with input hashes and stopping reasons;
- `scripts/evidence.py` — a local SQLite FTS5/BM25 evidence index with source-linked passages.

**Important:** v0.4 deliberately reuses the v0.3 8,000-token SentencePiece tokenizer. Changing token identities would invalidate the learned embedding/output matrices.

The guided free-tier workflow is:

`notebooks/RehabLLM_v04_Clean_Enrich_SFT.ipynb`

Run its corpus preparation phase on CPU, persist the results, then switch to a GPU runtime for continued pretraining and SFT. See `docs/V0.4_PIPELINE.md` and `docs/INSTRUCTION_DATA.md`.

## Free GPU notebook

The easiest zero-cloud-cost path is the single notebook:

`notebooks/RehabLLM_Train_Free_GPU.ipynb`

It auto-detects **Google Colab** or **Kaggle**, verifies CUDA, restores/builds the corpus and tokenizer, trains the 17.4M model, resumes from the newest 500-step checkpoint after interruptions, evaluates the final model and packages the artefacts.

Open directly in Colab:

https://colab.research.google.com/github/ZenKOH/RehabLLM/blob/main/notebooks/RehabLLM_Train_Free_GPU.ipynb

For Kaggle, import the same notebook from GitHub and enable a GPU accelerator. See `docs/FREE_GPU_NOTEBOOK.md`.

## Quick start

### 1. Install

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
```

### 2. Fetch PMC Open Access material

Set a contact email as requested by NCBI E-Utilities:

```bash
export NCBI_EMAIL="you@example.com"
python scripts/fetch_pmc.py --retmax-per-query 250 --max-articles 2500
```

The fetcher uses NCBI E-Utilities for discovery, PMC OAI-PMH `dc:rights` metadata for article-level rights verification and PMC BioC for full text. The default allow-list is CC0, CC BY and CC BY-SA. It also excludes retraction notices, retracted articles, expressions of concern and correction notices from discovery.

### 3. Curate, deduplicate and split

```bash
python scripts/curate_corpus.py \
  --input data/raw/pmc_rehab.jsonl \
  --config configs/curation.yaml \
  --out-dir data/curated
```

Outputs include accepted/rejected JSONL records, corpus statistics, a build manifest and document-level `train.txt`, `val.txt` and `test.txt` files.

### 4. Train the tokenizer on training text only

```bash
python scripts/train_tokenizer.py \
  --input data/curated/train.txt \
  --prefix data/processed/rehab_sp \
  --vocab-size 8000
```

### 5. Tokenise train, validation and test sets

```bash
python scripts/prepare_data.py \
  --train-text data/curated/train.txt \
  --val-text data/curated/val.txt \
  --test-text data/curated/test.txt \
  --tokenizer data/processed/rehab_sp.model
```

### 6. Smoke-test training

```bash
python scripts/train_model.py \
  --config configs/tiny.yaml \
  --train data/processed/train.bin \
  --val data/processed/val.bin \
  --out checkpoints/tiny
```

Each run writes `run_manifest.json`, including model/training configuration, source Git commit, environment metadata and SHA-256 hashes of the training/validation token files.

### 7. Train the ~17M model

```bash
python scripts/train_model.py \
  --config configs/small.yaml \
  --train data/processed/train.bin \
  --val data/processed/val.bin \
  --out checkpoints/small
```

### 8. Evaluate on held-out text and domain prompts

```bash
python scripts/evaluate_model.py \
  --checkpoint checkpoints/small/final.pt \
  --tokenizer data/processed/rehab_sp.model \
  --test data/processed/test.bin \
  --out eval/small_v0.2.json
```

This records held-out loss/perplexity plus generated responses for the rehabilitation benchmark prompts and leaves fields for human review.

### 9. Generate text

```bash
python scripts/generate_text.py \
  --checkpoint checkpoints/small/final.pt \
  --tokenizer data/processed/rehab_sp.model \
  --prompt "Robot-assisted rehabilitation after stroke" \
  --max-new-tokens 120
```

## Corpus design

A small language model trained from scratch needs enough language diversity to learn syntax as well as domain concepts. The long-term corpus should therefore be a **mixture**, not only papers containing the word “robot”. The proposed mix is:

1. **Core rehabilitation** — functioning, assessment, therapy, outcomes, participation, service delivery.
2. **Rehabilitation robotics** — upper/lower limb, gait, hand, exoskeleton and end-effector systems.
3. **Neurotechnology** — FES, BCI, sensing, motor learning, human-machine interaction.
4. **Clinical populations** — stroke, SCI, TBI, Parkinson disease, cerebral palsy, amputation and musculoskeletal rehabilitation.
5. **Methods/evidence** — RCTs, systematic reviews, measurement, health economics, implementation and safety.

See `docs/CORPUS_STRATEGY.md`.

## Research guardrails

The source strategy uses official PMC/NCBI retrieval interfaces and records source rights and provenance. “Free to read” is not treated as equivalent to “licensed for reuse”. The default pipeline is deliberately conservative about licensing and research-integrity flags.

Key references are listed in `docs/RESEARCH_BASELINE.md` and `docs/V0.2_DATA_PIPELINE.md`.

The code and source documents are not medical advice. See `docs/SAFETY.md` and `MODEL_CARD.md`.

## What v0.2 is — and is not

**It is:**

- a real causal Transformer trained from scratch;
- inspectable enough to learn how LLMs work;
- domain-oriented and licence/provenance-aware;
- equipped with reproducible curation and evaluation scaffolding;
- suitable for experimentation, ablations and later domain adaptation.

**It is not:**

- a clinically validated model;
- a diagnostic or treatment system;
- expected to match modern billion-parameter models;
- ready for patient-facing deployment.

## Roadmap

- **v0.1** — core Transformer, tokenizer, corpus builder, training, generation, tests. ✅
- **v0.2** — rights verification, data cleaning/deduplication, document splits, experiment tracking and evaluation. ✅
- **v0.3** — first substantial free-GPU 17M baseline, resumable training and held-out evaluation. ✅
- **v0.4** — corpus autopsy/cleaning, targeted robotics enrichment, continued pretraining and supervised instruction tuning. 🚧
- **v0.4.1** — training/inference fixes, complete-answer preflight and matched evaluation tooling implemented; full v0.4 corpus/GPU experiment remains to be run and assessed.
- **v0.5.0** — RehabEvidence: local source-linked retrieval, curated evidence annotations and retrieval metrics implemented; independent real-corpus evaluation, semantic claim checking and generated cited answers remain future work.
- **v0.6** — tool use for literature search, calculations and evidence retrieval.

## Large files

Do not commit raw corpora or checkpoints to ordinary Git history. Keep GitHub for source, configs, tests and documentation. Store larger datasets/model artefacts in dedicated model/data storage such as Hugging Face Hub or object storage.

## Licence

Code: Apache-2.0. Training data retain their own licences; the code licence does **not** override source-data terms.
