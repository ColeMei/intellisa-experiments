#!/bin/bash
# Unified Dataset Generator for IaC Filter Training
# 
# Generates complete datasets with both per-tech and combined train/val/test files
# in a single organized directory structure.
#
# Usage: ./scripts/generate_unified_dataset.sh <model_suffix>
# Example: ./scripts/generate_unified_dataset.sh claude_sonnet_4

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check arguments
if [ $# -ne 1 ]; then
    echo -e "${RED}Error: Missing model suffix${NC}"
    echo "Usage: $0 <model_suffix>"
    echo "Example: $0 claude_sonnet_4"
    echo ""
    echo "Available model suffixes:"
    echo "  - claude_sonnet_4"
    echo "  - grok_4_fast"
    echo "  - gpt5"
    exit 1
fi

MODEL_SUFFIX="$1"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_BASE="${PROJECT_ROOT}/experiments/iac_filter_training/data"
OUTPUT_BASE="${DATA_BASE}/formatted_dataset_${MODEL_SUFFIX}"

# Use conda research environment Python
PYTHON="/opt/anaconda3/envs/research/bin/python"

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Unified Dataset Generator${NC}"
echo -e "${BLUE}============================================${NC}"
echo -e "Model: ${GREEN}${MODEL_SUFFIX}${NC}"
echo -e "Output: ${GREEN}${OUTPUT_BASE}${NC}"
echo ""

# Check if LLM results exist
missing_results=0
for tech in chef ansible puppet; do
    results_dir="${DATA_BASE}/${tech}/llm_results_${MODEL_SUFFIX}"
    if [ ! -d "$results_dir" ]; then
        echo -e "${RED}✗ Missing LLM results: ${results_dir}${NC}"
        missing_results=1
    else
        echo -e "${GREEN}✓ Found LLM results: ${tech}/llm_results_${MODEL_SUFFIX}${NC}"
    fi
done

if [ $missing_results -eq 1 ]; then
    echo -e "${RED}Error: Missing LLM results. Please run post_filter.py first.${NC}"
    exit 1
fi

echo ""
echo -e "${YELLOW}Step 1/3: Generating per-tech datasets...${NC}"

# Generate per-tech datasets
for tech in chef ansible puppet; do
    echo -e "${BLUE}Processing ${tech}...${NC}"
    
    "${PYTHON}" "${PROJECT_ROOT}/src/iac_filter_training/dataset_formatter.py" \
        --iac-tech "${tech}" \
        --results-dir "${DATA_BASE}/${tech}/llm_results_${MODEL_SUFFIX}" \
        --output-dir "${OUTPUT_BASE}"
    
    # Copy test file if exists
    test_source="${DATA_BASE}/${tech}/formatted_dataset/${tech}_test.jsonl"
    test_dest="${OUTPUT_BASE}/${tech}/${tech}_test.jsonl"
    
    if [ -f "$test_source" ]; then
        cp "$test_source" "$test_dest"
        echo -e "  ${GREEN}✓ Copied test file${NC}"
    else
        echo -e "  ${YELLOW}⚠ No test file found at ${test_source}${NC}"
    fi
    
    echo ""
done

echo -e "${YELLOW}Step 2/3: Generating combined dataset...${NC}"

# Generate combined dataset
"${PYTHON}" "${PROJECT_ROOT}/src/iac_filter_training/dataset_formatter.py" \
    --combined \
    --data-dir "${DATA_BASE}" \
    --results-dir "${DATA_BASE}" \
    --output-dir "${OUTPUT_BASE}" \
    --model-suffix "${MODEL_SUFFIX}"

# Copy combined test file if exists
combined_test_source="${DATA_BASE}/formatted_dataset/combined_test.jsonl"
combined_test_dest="${OUTPUT_BASE}/combined_test.jsonl"

if [ -f "$combined_test_source" ]; then
    cp "$combined_test_source" "$combined_test_dest"
    echo -e "${GREEN}✓ Copied combined test file${NC}"
else
    # Try to create combined test from per-tech tests
    echo -e "${YELLOW}⚠ No combined test file found, creating from per-tech tests...${NC}"
    
    # Concatenate per-tech test files
    > "$combined_test_dest"  # Create empty file
    for tech in chef ansible puppet; do
        test_file="${DATA_BASE}/${tech}/formatted_dataset/${tech}_test.jsonl"
        if [ -f "$test_file" ]; then
            cat "$test_file" >> "$combined_test_dest"
            echo -e "  ${GREEN}✓ Added ${tech} test samples${NC}"
        fi
    done
    
    if [ -s "$combined_test_dest" ]; then
        echo -e "${GREEN}✓ Created combined test file${NC}"
    else
        echo -e "${YELLOW}⚠ No test files found${NC}"
    fi
fi

echo ""
echo -e "${YELLOW}Step 3/3: Verifying dataset structure...${NC}"

# Verify and report structure
echo ""
echo -e "${GREEN}Dataset structure:${NC}"
echo "----------------------------------------"

total_train=0
total_val=0
total_test=0

for tech in chef ansible puppet; do
    tech_dir="${OUTPUT_BASE}/${tech}"
    train_file="${tech_dir}/${tech}_train.jsonl"
    val_file="${tech_dir}/${tech}_val.jsonl"
    test_file="${tech_dir}/${tech}_test.jsonl"
    
    if [ -f "$train_file" ]; then
        train_count=$(wc -l < "$train_file")
        val_count=$(wc -l < "$val_file")
        test_count=0
        if [ -f "$test_file" ]; then
            test_count=$(wc -l < "$test_file")
        fi
        
        total_train=$((total_train + train_count))
        total_val=$((total_val + val_count))
        total_test=$((total_test + test_count))
        
        echo -e "${tech}:"
        echo -e "  train: ${train_count} samples"
        echo -e "  val:   ${val_count} samples"
        echo -e "  test:  ${test_count} samples"
    fi
done

echo "----------------------------------------"
combined_train="${OUTPUT_BASE}/combined_train.jsonl"
combined_val="${OUTPUT_BASE}/combined_val.jsonl"
combined_test="${OUTPUT_BASE}/combined_test.jsonl"

if [ -f "$combined_train" ]; then
    combined_train_count=$(wc -l < "$combined_train")
    combined_val_count=$(wc -l < "$combined_val")
    combined_test_count=0
    if [ -f "$combined_test" ]; then
        combined_test_count=$(wc -l < "$combined_test")
    fi
    
    echo -e "${GREEN}combined:${NC}"
    echo -e "  train: ${combined_train_count} samples"
    echo -e "  val:   ${combined_val_count} samples"
    echo -e "  test:  ${combined_test_count} samples"
fi

echo "----------------------------------------"

# Check for model name in samples
echo ""
echo -e "${YELLOW}Verifying model labels...${NC}"
if [ -f "$combined_train" ]; then
    sample_source=$(head -1 "$combined_train" | "${PYTHON}" -c "import json, sys; print(json.load(sys.stdin).get('source', 'unknown'))" 2>/dev/null || echo "unknown")
    echo -e "Model source: ${GREEN}${sample_source}${NC}"
fi

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}✓ Dataset generation complete!${NC}"
echo -e "${GREEN}============================================${NC}"
echo -e "Location: ${BLUE}${OUTPUT_BASE}${NC}"
echo ""
echo "Final structure:"
echo "formatted_dataset_${MODEL_SUFFIX}/"
echo "├── chef/"
echo "│   ├── chef_train.jsonl"
echo "│   ├── chef_val.jsonl"
echo "│   └── chef_test.jsonl"
echo "├── ansible/"
echo "│   ├── ansible_train.jsonl"
echo "│   ├── ansible_val.jsonl"
echo "│   └── ansible_test.jsonl"
echo "├── puppet/"
echo "│   ├── puppet_train.jsonl"
echo "│   ├── puppet_val.jsonl"
echo "│   └── puppet_test.jsonl"
echo "├── combined_train.jsonl"
echo "├── combined_val.jsonl"
echo "└── combined_test.jsonl"
echo ""
