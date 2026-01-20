# LLM Post-Filter

## Purpose

Hybrid approach combining GLITCH static analysis with LLM semantic filtering to reduce false positives.

## Status

**Main Approach** - Selected methodology based on superior precision/recall balance.

## Key Features

- Two-stage pipeline: GLITCH detection → LLM filtering
- Multi-provider support (OpenAI, Anthropic, Ollama, OpenRouter)
- Configurable context window and prompt templates
- Significant precision improvement while maintaining recall

## Usage

See `docs/LLM_PostFilter.md` for complete documentation.

**Execution**: `experiments/llm_postfilter/notebooks/02_llm_experiment.ipynb`
