# Installation & Setup Guide

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 2GB free disk space
- 4GB RAM minimum (8GB recommended for all models)

## Step-by-Step Installation

### 1. Extract the Project

```bash
# If you downloaded a zip file
unzip ecommerce_profit_prediction.zip
cd ecommerce_profit_prediction

# Or if cloning from git
git clone <repository-url>
cd ecommerce_profit_prediction
```

### 2. Create Virtual Environment (Recommended)

**On Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This will install:
- pandas, numpy (data manipulation)
- scikit-learn (ML framework)
- xgboost, lightgbm, catboost (gradient boosting)
- matplotlib, seaborn (visualization)
- And more...

### 4. Verify Installation

```bash
python -c "import pandas, sklearn, xgboost, lightgbm, catboost; print('All packages installed successfully!')"
```

### 5. Check Data File

```bash
ls -lh data/ecommerce_sales_data.csv
```

Should show your CSV file (should be present already).

## Quick Test Run

### Test 1: Data Loading
```bash
python examples.py
# Select option 1 (Data Exploration)
```

### Test 2: Single Model
```bash
python examples.py
# Select option 3 (Train Single Model)
```

### Test 3: Full Pipeline (takes 5-10 minutes)
```bash
python main.py
```

## Troubleshooting

### Issue: Command 'python' not found
**Solution**: Try `python3` instead:
```bash
python3 main.py
```

### Issue: Permission denied
**Solution**: Make scripts executable:
```bash
chmod +x main.py examples.py
```

### Issue: Module not found errors
**Solution**: Reinstall dependencies:
```bash
pip uninstall -r requirements.txt -y
pip install -r requirements.txt
```

### Issue: Out of memory
**Solution**: Edit `config/config.yaml` and disable heavy models:
```yaml
models:
  catboost:
    enabled: false
  lightgbm:
    enabled: false
  random_forest:
    enabled: false
```

### Issue: Slow training
**Solution**: Reduce hyperparameter search space in `config/config.yaml`:
```yaml
tuning:
  method: 'randomized'
  n_iter: 10  # Reduce from 20 to 10
```

### Issue: CUDA/GPU errors (XGBoost/LightGBM)
**Solution**: Force CPU usage by adding to config:
```yaml
models:
  xgboost:
    params:
      tree_method: ['hist']  # Use CPU
```

## Verification Checklist

After installation, verify:

- [ ] Python 3.8+ installed: `python --version`
- [ ] Virtual environment activated: `which python` (should show venv path)
- [ ] All packages installed: `pip list | grep -E "pandas|sklearn|xgboost"`
- [ ] Data file present: `ls data/*.csv`
- [ ] Config file present: `ls config/config.yaml`
- [ ] Can import modules: `python -c "from src.utils import load_config; print('OK')"`

## Development Setup (Optional)

For development/contribution:

### 1. Install Development Dependencies
```bash
pip install pytest pytest-cov black flake8 mypy
```

### 2. Install Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
```

### 3. Run Tests
```bash
pytest tests/
```

### 4. Check Code Style
```bash
black src/
flake8 src/
```

## Docker Setup (Optional)

If you prefer Docker:

```bash
# Build image
docker build -t ecommerce-profit-prediction .

# Run container
docker run -v $(pwd)/data:/app/data \
           -v $(pwd)/outputs:/app/outputs \
           ecommerce-profit-prediction
```

## IDE Setup

### VS Code
1. Install Python extension
2. Select interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → Choose venv
3. Install Jupyter extension for notebooks

### PyCharm
1. Open project directory
2. File → Settings → Project → Python Interpreter
3. Add venv as interpreter

### Jupyter Notebooks
```bash
pip install jupyter
jupyter notebook
# Navigate to notebooks/ directory
```

## Environment Variables (Optional)

Create `.env` file for sensitive config:
```bash
MODEL_PATH=models/
DATA_PATH=data/
API_KEY=your_key_here
```

Load in Python:
```python
from dotenv import load_dotenv
load_dotenv()
```

## Next Steps

After successful installation:

1. **Read QUICKSTART.md** for 5-minute tutorial
2. **Run examples.py** to understand components
3. **Execute main.py** for full pipeline
4. **Explore outputs/** to see results
5. **Modify config.yaml** to customize
6. **Read PROJECT_SUMMARY.md** for architecture details

## System Requirements

### Minimum
- CPU: 2 cores
- RAM: 4GB
- Storage: 2GB
- OS: Windows 10+, macOS 10.14+, Ubuntu 18.04+

### Recommended
- CPU: 4+ cores
- RAM: 8GB+
- Storage: 5GB
- OS: Latest versions
- GPU: Optional (for faster XGBoost/LightGBM)

## Support

If you encounter issues:

1. Check logs: `cat logs/pipeline_*.log`
2. Review error messages carefully
3. Search GitHub issues
4. Create new issue with:
   - Error message
   - Python version: `python --version`
   - OS information
   - Steps to reproduce

## Uninstallation

To completely remove:

```bash
# Deactivate virtual environment
deactivate

# Remove project directory
cd ..
rm -rf ecommerce_profit_prediction

# Remove virtual environment
rm -rf venv
```

---

**Installation complete! Ready to predict profits! 🚀**
