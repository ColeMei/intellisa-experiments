# IaC Filter Training Dataset Generation

## Purpose

Generate pseudo-labeled training datasets from GLITCH detections using strong LLMs as labelers.

## Status

**Completed** - 3 datasets ready for model training.

## Output

- `claude_sonnet_4`: 2,300 samples (Claude Sonnet 4.0 labels)
- `gpt5`: 2,300 samples (GPT-5 labels)
- `grok_4_fast`: 2,298 samples (Grok-4-fast labels)

**Location**: `data/iac_filter_training/datasets/`

## Usage

See `docs/iac_filter_training.md` for complete documentation.

**Quick Start**: `./scripts/generate_unified_dataset.sh <model_suffix>`
