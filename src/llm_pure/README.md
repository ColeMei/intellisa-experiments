# LLM Pure Detection

## Purpose

Direct security smell detection using LLMs without static analysis pre-filtering.

## Status

**Baseline Comparison** - Used to evaluate LLM standalone performance vs. hybrid post-filtering approach.

## Key Findings

- Limited recall compared to GLITCH static analysis
- Inconsistent performance across security smell categories
- Post-filter approach (GLITCH + LLM) demonstrates superior results

## Usage

See `docs/LLM_Pure.md` for complete documentation.

**Execution**: `experiments/llm_pure/run_evaluation.py`
