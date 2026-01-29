# E-commerce Profit Prediction Pipeline

A complete end-to-end machine learning pipeline for predicting e-commerce profits using regression models.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Pipeline Steps](#pipeline-steps)
- [Configuration](#configuration)
- [Usage Examples](#usage-examples)
- [Model Performance](#model-performance)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a comprehensive ML pipeline for predicting e-commerce profits based on historical sales data. The pipeline includes:

- Automated data ingestion and validation
- Advanced feature engineering
- Multiple regression models (Linear, Ridge, Lasso, Random Forest, XGBoost, LightGBM, CatBoost)
- Hyperparameter tuning
- Comprehensive model evaluation and visualization
- Production-ready prediction interface

## ✨ Features

- **Complete Pipeline**: From raw data to predictions
- **Multiple Models**: 7 different regression models
- **Hyperparameter Tuning**: Automated GridSearch/RandomizedSearch
- **Feature Engineering**: Date features, interaction features, aggregated statistics
- **Visualization**: Actual vs Predicted, Residuals, Feature Importance, Model Comparison
- **Production Ready**: Easy to deploy and use for predictions
- **Configurable**: YAML-based configuration for easy customization
- **Logging**: Comprehensive logging for debugging and monitoring

## 📁 Project Structure

```
ecommerce_profit_prediction/
│
├── config/
│   └── config.yaml                 # Pipeline configuration
│
├── data/
│   ├── ecommerce_sales_data.csv   # Raw data
│   └── processed/                  # Processed data splits
│
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Utility functions
│   ├── data_ingestion.py          # Data loading and splitting
│   ├── feature_engineering.py     # Feature creation
│   ├── data_preprocessing.py      # Data cleaning and encoding
│   ├── model_training.py          # Model training
│   ├── model_evaluation.py        # Model evaluation
│   └── model_prediction.py        # Prediction interface
│
├── models/                         # Saved models
├── outputs/
│   ├── plots/                     # Visualization outputs
│   ├── reports/                   # Performance reports
│   └── predictions/               # Prediction results
│
├── logs/                          # Pipeline logs
├── notebooks/                     # Jupyter notebooks
├── tests/                         # Unit tests
│
├── main.py                        # Main pipeline orchestrator
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- pip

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

## 🏃 Quick Start

### Run the Complete Pipeline

```bash
python main.py
```

This will:
1. Load and validate the data
2. Create engineered features
3. Preprocess the data
4. Train all models with hyperparameter tuning
5. Evaluate models on test set
6. Generate visualizations and reports
7. Save the best model
8. Make predictions

### Custom Configuration

```bash
python main.py --config path/to/custom_config.yaml
```

## 🔄 Pipeline Steps

### 1. Data Ingestion
- Loads CSV data
- Validates schema and data quality
- Splits into train/validation/test sets (70%/10%/20%)

### 2. Feature Engineering
- **Date Features**: Year, month, day, day of week, quarter, is_weekend, etc.
- **Interaction Features**: Price per unit, profit margin, profit per unit
- **Aggregated Features**: Product/Category/Region-level statistics
- **Categorical Encoding**: Sales volume categories, quantity categories

### 3. Data Preprocessing
- **Missing Value Handling**: Imputation with median/mode
- **Outlier Treatment**: IQR or Z-score based capping
- **Encoding**: One-hot or label encoding for categorical features
- **Scaling**: StandardScaler, MinMaxScaler, or RobustScaler

### 4. Model Training
Trains the following models with hyperparameter tuning:
- Linear Regression (baseline)
- Ridge Regression
- Lasso Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost

### 5. Model Evaluation
Generates comprehensive evaluation metrics and visualizations:
- RMSE, MAE, R², MAPE
- Actual vs Predicted plots
- Residual analysis
- Feature importance
- Model comparison charts

### 6. Predictions
- Load best model
- Make predictions on new data
- Export results with error analysis

## ⚙️ Configuration

Edit `config/config.yaml` to customize:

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
  outlier_method: 'iqr'  # or 'zscore'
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

## 📊 Usage Examples

### Train Models

```python
from src.utils import load_config
from main import MLPipeline

# Run complete pipeline
pipeline = MLPipeline('config/config.yaml')
pipeline.run_complete_pipeline()
```

### Make Predictions

```python
from src.model_prediction import ModelPredictor
from src.utils import load_config

config = load_config('config/config.yaml')
predictor = ModelPredictor(config)

# Load model and preprocessors
predictor.load_pipeline(
    'models/xgboost_model.pkl',
    preprocessor,
    feature_engineer
)

# Predict on new data
predictions = predictor.predict_and_save(
    'data/new_data.csv',
    'outputs/predictions/results.csv'
)
```

### Evaluate Specific Model

```python
from src.model_evaluation import ModelEvaluator
from src.utils import load_model

evaluator = ModelEvaluator(config)
model = load_model('models/xgboost_model.pkl')

metrics, predictions = evaluator.generate_evaluation_report(
    model, X_test, y_test, 'XGBoost', feature_names, 'outputs'
)
```

## 📈 Model Performance

Example results (will vary based on data):

| Model | RMSE | MAE | R² | MAPE |
|-------|------|-----|-----|------|
| XGBoost | 125.3 | 87.2 | 0.92 | 8.5% |
| LightGBM | 128.1 | 89.5 | 0.91 | 8.8% |
| Random Forest | 135.7 | 95.3 | 0.89 | 9.2% |
| CatBoost | 130.2 | 91.1 | 0.90 | 9.0% |
| Ridge | 165.4 | 118.7 | 0.82 | 12.1% |

## 🔍 Key Features Identified

Top features influencing profit prediction:
1. Sales amount
2. Quantity
3. Price per unit
4. Product category
5. Region
6. Month/Quarter
7. Product-level average profit

## 📝 Output Files

After running the pipeline, you'll find:

- **Models**: `models/*.pkl` - Trained model files
- **Plots**: `outputs/plots/` - All visualizations
- **Reports**: `outputs/reports/` - Performance summaries
- **Predictions**: `outputs/predictions/` - Prediction results
- **Logs**: `logs/` - Detailed execution logs

## 🧪 Testing

Run unit tests:
```bash
python -m pytest tests/
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License.

## 👥 Authors

- Your Name

## 🙏 Acknowledgments

- Scikit-learn for ML framework
- XGBoost, LightGBM, CatBoost teams for gradient boosting implementations
- The open-source community

## 📧 Contact

For questions or support, please open an issue or contact [your-email@example.com]

---

**Happy Predicting! 🎯**
