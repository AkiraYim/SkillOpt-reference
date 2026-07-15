# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SkillOpt is an agentic skill optimization framework that treats skill documents (`.md` files) as trainable parameters. It uses a 6-stage training loop (ReflACT) to evolve skills through feedback, analogous to neural network training: rollout → reflect → aggregate → select → update → gate.

Key outputs:
- `best_skill.md`: The optimized skill artifact (typically 300-2,000 tokens)
- Training history, step records, and skill versions under `outputs/<run_id>/`

## Common Commands

### Installation & Setup

```bash
pip install -e "."                     # Core package
pip install -e ".[dev]"                # Development tools (ruff, pytest)
pip install -e ".[claude]"             # Claude backend
pip install -e ".[alfworld]"           # ALFWorld benchmark
pip install -e ".[webui]"              # Gradio dashboard
pip install -e ".[all]"                # All optional deps
```

### Training

```bash
python scripts/train.py --config configs/searchqa/default.yaml
python scripts/train.py --config configs/alfworld/default.yaml --batch_size 40 --num_epochs 2
python scripts/train.py --config configs/docvqa/default.yaml --cfg-options train.seed=123 optimizer.learning_rate=3
```

### Evaluation

```bash
python scripts/eval_only.py --config configs/searchqa/default.yaml --skill outputs/<run_id>/skills/best_skill.md
```

### WebUI Dashboard

```bash
pip install -e ".[webui]"
python -m skillopt_webui.app --port 7860 --host 0.0.0.0
```

### SkillOpt-Sleep (Nightly Self-Evolution)

```bash
skillopt-sleep run --project /path/to/project    # Full cycle
skillopt-sleep dry-run --project .               # Report only, no staging
skillopt-sleep status --project .                # Show state + proposals
skillopt-sleep adopt --project .                 # Apply latest staged proposal
skillopt-sleep schedule --project . --hour 3 --minute 17  # Set up nightly cron
```

### Testing & Linting

```bash
pytest                                             # Run all tests
pytest tests/test_gate.py -v                       # Single test file
ruff check .                                       # Lint
ruff format .                                      # Format
```

## Architecture

### Core Training Loop (ReflACTTrainer)

Location: [skillopt/engine/trainer.py](skillopt/engine/trainer.py)

6-stage pipeline per step:
1. **Rollout**: Target model executes tasks with current skill → trajectories + scores
2. **Reflect**: Optimizer analyzes failed trajectories → edit patches
3. **Aggregate**: Merge similar patches hierarchically
4. **Select**: Rank patches, clip to `learning_rate` (edit_budget)
5. **Update**: Apply selected edits to skill document
6. **Gate**: Validate on selection split; accept only if score improves

Epoch boundary mechanisms:
- **Slow Update** (epoch 2+): Longitudinal comparison → inject guidance into skill
- **Meta Skill**: Cross-epoch strategy memory for reflection context

### Environment Adapter Pattern

Location: [skillopt/envs/base.py](skillopt/envs/base.py)

Abstract `EnvAdapter` class connects benchmarks to the trainer. Key methods to implement:
- `build_train_env(batch_size, seed)` → environment manager
- `build_eval_env(env_num, split, seed)` → evaluation environment
- `rollout(env_manager, skill_content, out_dir)` → list of `{"id", "hard", "soft", ...}`
- `reflect(results, skill_content, out_dir)` → list of patch dicts (default: delegates to `skillopt/gradient/reflect.py`)
- `get_task_types()` → list of task type names

Benchmarks: `alfworld`, `searchqa`, `docvqa`, `livemathematicianbench`, `officeqa`, `spreadsheetbench`

### Model Backend Router

Location: [skillopt/model/router.py](skillopt/model/router.py)

Backend functions:
- `chat_optimizer(system, user, ...)` → optimizer model calls
- `chat_target(system, user, ...)` → target model calls
- `set_backend(name)` → switch active backend

Supported backends: `azure_openai`, `openai_chat`, `claude_chat`, `codex_exec`, `claude_code_exec`, `qwen_chat`, `minimax_chat`

### Configuration System

Location: [skillopt/config.py](skillopt/config.py)

Two formats:
- **Structured** (new): YAML with sections (`model`, `train`, `gradient`, `optimizer`, `evaluation`, `env`) + `_base_` inheritance
- **Flat** (legacy): All keys at top level

Key config sections:
- `model.backend`, `model.optimizer`, `model.target` — backend and model IDs
- `train.num_epochs`, `train.batch_size` — training hyperparameters
- `optimizer.learning_rate` — edit budget per step (max edits)
- `optimizer.lr_scheduler` — `constant` / `linear` / `cosine` / `autonomous`
- `optimizer.skill_update_mode` — `patch` / `rewrite_from_suggestions` / `full_rewrite_minibatch`
- `evaluation.use_gate` — enable/disable validation gating

### SkillOpt-Sleep Package

Location: [skillopt_sleep/](skillopt_sleep/)

Nightly offline self-evolution engine for local coding agents (Claude Code / Codex / Copilot):
- Harvest session transcripts → Mine recurring tasks → Replay with skill → Gate → Consolidate
- State persisted in `~/.skillopt-sleep/<project>/state.json`
- Staged proposals in `~/.skillopt-sleep/<project>/staging/`

## Extending the Framework

### Adding a New Benchmark

1. Create package `skillopt/envs/<name>/` with:
   - `adapter.py`: `EnvAdapter` subclass
   - `dataloader.py`: Load/split dataset
   - `rollout.py`: Execute episodes
   - `reflect.py`: (optional) Custom reflection logic
   - `initial.md`: Seed skill document
2. Register in `scripts/train.py` `_ENV_REGISTRY`
3. Add config `configs/<name>/default.yaml` with `_base_: ../_base_/default.yaml`

Reference: [docs/guide/new-benchmark.md](docs/guide/new-benchmark.md), template at `skillopt/envs/_template/`

### Adding a New Model Backend

1. Create `skillopt/model/<name>_backend.py` with functions:
   - `chat_optimizer(...)`, `chat_target(...)`, `chat_with_deployment(...)`
   - `get_token_summary()`, `reset_token_tracker()`
   - `set_reasoning_effort(effort)`, `set_target_deployment(name)`, `set_optimizer_deployment(name)`
2. Register in `skillopt/model/common.py` + `backend_config.py`
3. Wire through router in `skillopt/model/__init__.py`

Reference: [docs/guide/new-backend.md](docs/guide/new-backend.md)

## Key File Locations

```
skillopt/
  engine/trainer.py      # Main ReflACTTrainer class
  envs/base.py           # EnvAdapter abstract base
  envs/*/adapter.py      # Benchmark adapters
  model/router.py        # Backend router
  config.py              # Config loading + inheritance
  gradient/reflect.py    # Minibatch reflection
  optimizer/             # Edit selection, scheduling, skill update modes
  evaluation/gate.py     # Validation gating

skillopt_sleep/
  cycle.py               # Main sleep cycle orchestration
  harvest_sources.py     # Transcript harvesting
  mine.py                # Task mining
  replay.py              # Skill replay with backend
  gate.py                # Held-out validation gate
  consolidate.py         # Skill consolidation

scripts/
  train.py               # CLI entry point for training
  eval_only.py           # Standalone skill evaluation

configs/
  _base_/default.yaml    # Base config (inherits from nothing)
  <env>/default.yaml     # Environment-specific configs

data/
  <env>_id_split/        # Pre-split train/val/test manifests
```

## Output Structure

```
outputs/<env>/<timestamp>/  or  outputs/skillopt_<env>_<model>_<timestamp>/
  steps/step_XXXX/
    candidate_skill.md
    step_record.json
    trajectory_digest.json
    merged_patch.json
    ranked_edits.json
    selection_eval/
  slow_update/epoch_XX/
  meta_skill/epoch_XX/
  skills/
    skill_v0000.md  ...  skill_vXXXX.md
  best_skill.md
  history.json
  config.json
  runtime_state.json
```

## Deep Learning Analogy

SkillOpt mirrors neural network training:

| DL Concept | SkillOpt Equivalent |
|---|---|
| Weights | Skill document content |
| Forward pass | Rollout (target executes tasks) |
| Backward pass | Reflect (optimizer analyzes failures) |
| Gradients | Edit patches |
| Gradient clipping | Select (cap edits per step) |
| Learning rate | `optimizer.learning_rate` (edit_budget) |
| LR scheduler | `optimizer.lr_scheduler` |
| Momentum | Slow Update at epoch boundary |
| Optimizer memory | Meta Skill across epochs |
| Validation set | Selection split (gate) |
| Training epochs | `train.num_epochs` |
| Batch size | `train.batch_size` |

See [docs/guide/dl-analogy.md](docs/guide/dl-analogy.md) for full mapping.

## Environment Variables

Required for model backends:

```bash
# Azure OpenAI (default backend)
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_AUTH_MODE=azure_cli  # or api_key, managed_identity

# OpenAI direct
OPENAI_API_KEY=sk-...

# Anthropic Claude
ANTHROPIC_API_KEY=sk-ant-...
```

See `.env.example` for full template.