# IntelliSA-Experiments

> **Project Hub**: [IntelliSA](../00.IntelliSA)  
> **This repository**: Early-stage methodology exploration  
> See the hub for paper materials, artifact manifest, and links to all repositories.

## Overview

This repository contains early-stage methodology exploration for **IntelliSA** (An Intelligent Analyzer for IaC Security Smell Detection via Rule and Neural Inference). We investigate how combining rule-based static analysis with neural inference can reduce false positives while maintaining high recall.

## Research Question

Can neural inference post-filtering reduce false positives from rule-based static analysis tools without sacrificing detection of real security issues?

## Key Contribution

IntelliSA leverages neural semantic understanding to distinguish between:

- True security vulnerabilities vs false alarms
- Real secrets vs placeholder examples
- Security-critical comments vs general TODOs
- Actual weak crypto usage vs documentation mentions

This addresses the alert fatigue problem that prevents widespread adoption of security analysis tools.

## Target Security Smells

We focus on 4 security smell categories where semantic understanding provides value:

1. **Hardcoded secrets** - Distinguish real secrets from placeholders
2. **Suspicious comments** - Identify security-relevant vs general comments
3. **Weak cryptography** - Detect actual usage vs documentation
4. **Insecure HTTP** - Identify HTTP without SSL/TLS

These smells benefit most from contextual analysis rather than pattern matching.

## Approach

**Pure LLM** - Direct security smell detection

- Limited recall compared to static analysis tools
- Inconsistent performance across security categories

**IntelliSA (Rule + Neural)** - Neural inference as intelligent filter for static analysis results

- Significant precision improvement over baseline
- Maintains strong recall performance
- Selected as optimal approach

## Repository Structure

```
├── data/
│   ├── oracle-dataset-*/         # Ground truth IaC scripts
│   └── iac_filter_training/      # Training datasets (3 LLM variants)
├── experiments/
│   ├── llm_pure/                 # Pure LLM evaluation scripts
│   ├── llm_postfilter/           # IntelliSA evaluation notebooks
│   └── iac_filter_training/      # Dataset generation workflow
├── results/                      # Experiment outputs
├── scripts/                      # Utility scripts
└── src/
    ├── llm_pure/                 # Pure LLM detection
    ├── llm_postfilter/           # IntelliSA implementation
    ├── iac_filter_training/      # Dataset generation pipeline
    └── prompts/                  # Prompt templates
```

## Status

**Completed**:

- Methodology evaluation
- Dataset generation
- Pipeline implementation

**Datasets**: Training datasets ready for model fine-tuning

- 1,840 train / 230 val / 230 test

Located in: `data/iac_filter_training/datasets/`
