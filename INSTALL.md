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
