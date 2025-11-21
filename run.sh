#!/bin/bash
# Retail Summarizer Launcher
# Author: Olivier Vitrac, PhD, HDR
# Email: olivier.vitrac@adservio.fr

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Retail Summarizer - Exhibition App${NC}"
echo -e "${GREEN}  Adservio Innovation Lab${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Conda initialization function
condainit ()
{
    __conda_setup="$('/home/olivi/anaconda3/bin/conda' 'shell.bash' 'hook' 2> /dev/null)";
    if [ $? -eq 0 ]; then
        eval "$__conda_setup";
    else
        if [ -f "/home/olivi/anaconda3/etc/profile.d/conda.sh" ]; then
            . "/home/olivi/anaconda3/etc/profile.d/conda.sh";
        else
            export PATH="/home/olivi/anaconda3/bin:$PATH";
        fi;
    fi;
    unset __conda_setup
}

# Initialize conda
echo -e "${YELLOW}[1/4]${NC} Initializing Conda..."
condainit

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Error: Conda not found. Please check your installation.${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} Conda initialized"
echo ""

# Activate environment
echo -e "${YELLOW}[2/4]${NC} Activating environment: retail-summarizer..."
conda activate retail-summarizer

if [ $? -ne 0 ]; then
    echo -e "${RED}Error: Failed to activate retail-summarizer environment.${NC}"
    echo -e "${YELLOW}Hint: Run 'conda env create -f environment.yaml' first${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} Environment activated"
echo ""

# Check if Ollama is running
echo -e "${YELLOW}[3/4]${NC} Checking Ollama status..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${GREEN}✓${NC} Ollama is running"
    # Show available models
    MODEL_COUNT=$(curl -s http://localhost:11434/api/tags | python -c "import sys, json; print(len(json.load(sys.stdin)['models']))" 2>/dev/null)
    if [ ! -z "$MODEL_COUNT" ]; then
        echo -e "  Available models: ${GREEN}${MODEL_COUNT}${NC}"
    fi
else
    echo -e "${YELLOW}⚠${NC}  Ollama not detected at localhost:11434"
    echo -e "${YELLOW}Hint: Run 'ollama serve' in another terminal${NC}"
fi
echo ""

# Launch Streamlit app
echo -e "${YELLOW}[4/4]${NC} Launching Streamlit app..."
echo -e "${GREEN}========================================${NC}"
echo -e "App will open at: ${GREEN}http://localhost:8501${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo -e "${YELLOW}Press Ctrl+C to stop the application${NC}"
echo ""

# Run the app
streamlit run app.py

# Cleanup message (shown after Ctrl+C)
echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Application stopped.${NC}"
echo -e "${GREEN}Thank you for using Retail Summarizer!${NC}"
echo -e "${GREEN}========================================${NC}"
