# Quick Start Guide

Get up and running with the E-commerce Profit Prediction Pipeline in 5 minutes!

## 🚀 Installation (1 minute)

```bash
# Install dependencies
pip install -r requirements.txt
```

## 🎯 Run the Pipeline (2 minutes)

### Option 1: Run Complete Pipeline

```bash
python main.py
```

This will:
- ✅ Load and validate data
- ✅ Engineer features
- ✅ Train 7 different models
- ✅ Generate evaluation reports
- ✅ Create visualizations
- ✅ Save best model
- ✅ Make predictions

### Option 2: Try Examples

```bash
python examples.py
```

Choose from:
1. Data Exploration
2. Feature Engineering
3. Train Single Model
4. Compare Models
5. Generate Visualizations

## 📊 Check Results

After running the pipeline, check these directories:

### Models
```bash
ls -lh models/
```
You'll find:
- `linearregression_model.pkl`
- `xgboost_model.pkl`
- `lightgbm_model.pkl`
- `catboost_model.pkl`
- And more...

### Visualizations
```bash
ls -lh outputs/plots/
```
You'll find plots for each model:
- Actual vs Predicted
- Residuals
- Feature Importance
- Error Distribution

### Reports
```bash
cat outputs/reports/model_summary_*.csv
```
Performance comparison of all models

### Predictions
```bash
head outputs/predictions/predictions_*.csv
```
Final predictions with error analysis

## 🎨 Customize Configuration

Edit `config/config.yaml` to customize:

```yaml
# Enable/disable models
models:
  xgboost:
    enabled: true  # Set to false to skip
  
# Adjust hyperparameters
  xgboost:
    params:
      n_estimators: [50, 100, 200]  # Add/remove values
      max_depth: [3, 5, 7, 10]
```

## 🔍 Quick Data Inspection

```python
import pandas as pd

# Load original data
df = pd.read_csv('data/ecommerce_sales_data.csv')
print(df.head())
print(df.info())

# Load predictions
pred_df = pd.read_csv('outputs/predictions/predictions_latest.csv')
print(pred_df[['Actual_Profit', 'Predicted_Profit', 'Prediction_Error']].head())
```

## 📈 View Model Performance

```python
import pandas as pd

# Load model comparison report
summary = pd.read_csv('outputs/reports/model_summary_latest.csv')
print(summary.sort_values('Val_R2', ascending=False))
```

## 🎓 Next Steps

1. **Explore Notebooks**: Check `notebooks/` for detailed analysis
2. **Tune Models**: Adjust hyperparameters in `config/config.yaml`
3. **Add Features**: Modify `src/feature_engineering.py`
4. **Deploy Model**: Use `src/model_prediction.py` for inference

## 🐛 Troubleshooting

### Issue: ModuleNotFoundError
```bash
# Make sure you're in the project directory
cd ecommerce_profit_prediction
# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: FileNotFoundError
```bash
# Check data file exists
ls data/ecommerce_sales_data.csv
```

### Issue: Out of Memory
Edit `config/config.yaml`:
```yaml
models:
  # Disable heavy models
  catboost:
    enabled: false
  lightgbm:
    enabled: false
```

## 💡 Pro Tips

1. **Start Small**: Disable heavy models first, enable them later
2. **Check Logs**: Look at `logs/pipeline_*.log` for detailed execution info
3. **Iterative Development**: Use `examples.py` to test individual components
4. **Version Control**: Models are saved with timestamps for easy tracking

## 🎉 Success Indicators

You'll know it's working when you see:

```
================================================================
PIPELINE COMPLETED SUCCESSFULLY!
================================================================
Best Model: XGBoost
Models saved to: models/
Plots saved to: outputs/plots/
Reports saved to: outputs/reports/
Predictions saved to: outputs/predictions/
================================================================
```

Happy Predicting! 🚀
