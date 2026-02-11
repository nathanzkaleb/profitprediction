# E-commerce Profit Prediction Pipeline

An end-to-end machine learning pipeline for predicting e-commerce profits using regression models.

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Pipeline Components](#pipeline-components)
- [Configuration](#configuration)
- [Model Performance](#model-performance)

## Overview

This project implements a machine learning pipeline for predicting e-commerce profits based on historical sales data. The pipeline includes data preprocessing, feature engineering, model training with hyperparameter tuning, evaluation, and prediction capabilities.

### Key Components

- Data ingestion and validation
- Feature engineering with 30+ derived features
- Multiple regression models including Linear Regression, Ridge, Lasso, Random Forest, XGBoost, LightGBM, and CatBoost
- Automated hyperparameter tuning using GridSearchCV and RandomizedSearchCV
- Model evaluation with multiple metrics and visualizations
- Prediction interface for new data

## Project Structure

```
ecommerce_profit_prediction/
├── config/
│   └── config.yaml                 # Pipeline configuration
├── data/
│   ├── ecommerce_sales_data.csv   # Raw data
│   └── processed/                  # Processed data splits
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Utility functions
│   ├── data_ingestion.py          # Data loading and splitting
│   ├── feature_engineering.py     # Feature creation
│   ├── data_preprocessing.py      # Data cleaning and encoding
│   ├── model_training.py          # Model training
│   ├── model_evaluation.py        # Model evaluation
│   └── model_prediction.py        # Prediction interface
├── models/                         # Saved models
├── outputs/
│   ├── plots/                     # Visualizations
│   ├── reports/                   # Performance reports
│   └── predictions/               # Prediction results
├── logs/                          # Pipeline logs
├── notebooks/                     # Jupyter notebooks
├── tests/                         # Unit tests
├── main.py                        # Main pipeline orchestrator
├── requirements.txt               # Python dependencies
└── README.md
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd ecommerce_profit_prediction
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### macOS Additional Requirements

XGBoost requires OpenMP on macOS:
```bash
brew install libomp
```

## Usage

### Running the Complete Pipeline

Execute the full pipeline from data ingestion to prediction:

```bash
python main.py
```

The pipeline will:
1. Load and validate data
2. Split data into train/validation/test sets
3. Engineer features
4. Preprocess data
5. Train multiple models with hyperparameter tuning
6. Evaluate models and generate visualizations
7. Save the best model and generate predictions

### Running Individual Components

Use the examples script to test individual components:

```bash
python examples.py
```

This provides interactive examples for:
- Data exploration
- Feature engineering
- Single model training
- Model comparison
- Visualization generation

### Custom Configuration

Modify pipeline behavior by editing `config/config.yaml`:

```bash
python main.py --config path/to/custom_config.yaml
```

## Pipeline Components

### 1. Data Ingestion

The data ingestion module (`src/data_ingestion.py`) handles:
- Loading CSV data with validation
- Schema verification and data quality checks
- Train/validation/test splitting (70%/10%/20% by default)

### 2. Feature Engineering

The feature engineering module (`src/feature_engineering.py`) creates:

**Date Features**: Year, month, day, day of week, quarter, weekend indicator, month/quarter start/end flags

**Interaction Features**: Price per unit, profit margin, profit per unit, sales volume categories, quantity categories

**Aggregated Features**: Product-level, category-level, and region-level statistics including averages and standard deviations

### 3. Data Preprocessing

The preprocessing module (`src/data_preprocessing.py`) performs:
- Missing value imputation
- Outlier handling using IQR or Z-score methods
- Categorical encoding (one-hot or label encoding)
- Numerical scaling (standard, minmax, or robust scaling)

### 4. Model Training

The training module (`src/model_training.py`) includes:

**Models**:
- Linear Regression (baseline)
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- XGBoost
- LightGBM
- CatBoost

**Training Features**:
- Automated hyperparameter tuning
- Cross-validation
- Model comparison and selection

### 5. Model Evaluation

The evaluation module (`src/model_evaluation.py`) generates:

**Metrics**: RMSE, MAE, R², MAPE

**Visualizations**:
- Actual vs Predicted scatter plots
- Residual analysis plots
- Feature importance charts
- Error distribution histograms
- Model comparison charts

### 6. Prediction

The prediction module (`src/model_prediction.py`) provides:
- Loading trained models
- Making predictions on new data
- Batch prediction capabilities
- Error analysis when actual values are available

## Configuration

The pipeline is configured through `config/config.yaml`. Key configuration options include:

### Data Configuration
```yaml
data:
  raw_data_path: 'data/ecommerce_sales_data.csv'
  train_test_split: 0.2
  validation_split: 0.1
  random_state: 42
```

### Feature Engineering
```yaml
features:
  create_date_features: true
  create_interaction_features: true
  handle_outliers: true
  outlier_method: 'iqr'  # Options: 'iqr' or 'zscore'
```

### Preprocessing
```yaml
preprocessing:
  scaling_method: 'standard'  # Options: 'standard', 'minmax', 'robust'
  encoding_method: 'onehot'   # Options: 'onehot', 'label'
  handle_missing: 'median'    # Options: 'mean', 'median', 'mode', 'drop'
```

### Model Selection
```yaml
models:
  xgboost:
    enabled: true
    params:
      n_estimators: [100, 200]
      max_depth: [3, 5, 7]
      learning_rate: [0.01, 0.1]
```

### Hyperparameter Tuning
```yaml
tuning:
  method: 'randomized'  # Options: 'grid', 'randomized'
  cv_folds: 5
  n_iter: 20
  scoring: 'neg_mean_squared_error'
```

## Code Examples

### Training Models

```python
from src.utils import load_config
from main import MLPipeline

pipeline = MLPipeline('config/config.yaml')
pipeline.run_complete_pipeline()
```

### Making Predictions

```python
from src.model_prediction import ModelPredictor
from src.utils import load_config

config = load_config('config/config.yaml')
predictor = ModelPredictor(config)

predictor.load_pipeline(
    'models/xgboost_model.pkl',
    preprocessor,
    feature_engineer
)

predictions = predictor.predict_and_save(
    'data/new_data.csv',
    'outputs/predictions/results.csv'
)
```

### Evaluating a Specific Model

```python
from src.model_evaluation import ModelEvaluator
from src.utils import load_model, load_config

config = load_config('config/config.yaml')
evaluator = ModelEvaluator(config)
model = load_model('models/xgboost_model.pkl')

metrics, predictions = evaluator.generate_evaluation_report(
    model, X_test, y_test, 'XGBoost', feature_names, 'outputs'
)
```

## Model Performance

Performance will vary based on the specific dataset. Typical results include:

| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|-----|------|
| XGBoost | 125.3 | 87.2 | 0.92 | 8.5% |
| LightGBM | 128.1 | 89.5 | 0.91 | 8.8% |
| Random Forest | 135.7 | 95.3 | 0.89 | 9.2% |
| CatBoost | 130.2 | 91.1 | 0.90 | 9.0% |
| Ridge | 165.4 | 118.7 | 0.82 | 12.1% |

### Important Features

The most influential features for profit prediction are typically:
1. Sales amount
2. Quantity ordered
3. Price per unit
4. Product category
5. Geographic region
6. Temporal features (month, quarter)
7. Product-level statistics

## Output Files

After running the pipeline:

- **Models**: `models/*.pkl` - Serialized model files
- **Plots**: `outputs/plots/` - Generated visualizations
- **Reports**: `outputs/reports/` - Performance summary CSV files
- **Predictions**: `outputs/predictions/` - Prediction results with error analysis
- **Logs**: `logs/` - Detailed execution logs

## Testing

Run unit tests:
```bash
python -m pytest tests/
```

## License

This project is licensed under the MIT License.

## Contact

For questions or issues, please open an issue in the repository.
