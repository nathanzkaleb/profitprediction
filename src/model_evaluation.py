"""
Model Evaluation Module
Handles model evaluation and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.utils import setup_logger, calculate_metrics
import os


class ModelEvaluator:
    """
    Class for model evaluation and visualization
    """
    
    def __init__(self, config, logger=None):
        """
        Initialize ModelEvaluator
        
        Args:
            config (dict): Configuration dictionary
            logger: Logger object
        """
        self.config = config
        self.logger = logger or setup_logger('ModelEvaluator')
        
        # Set plotting style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (10, 6)
    
    def plot_actual_vs_predicted(self, y_true, y_pred, model_name, output_path=None):
        """
        Plot actual vs predicted values
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name (str): Name of the model
            output_path (str): Path to save plot
        """
        plt.figure(figsize=(10, 6))
        
        plt.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Profit', fontsize=12)
        plt.ylabel('Predicted Profit', fontsize=12)
        plt.title(f'{model_name}: Actual vs Predicted', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved plot to {output_path}")
        
        plt.close()
    
    def plot_residuals(self, y_true, y_pred, model_name, output_path=None):
        """
        Plot residuals
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name (str): Name of the model
            output_path (str): Path to save plot
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Residual plot
        axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted Profit', fontsize=12)
        axes[0].set_ylabel('Residuals', fontsize=12)
        axes[0].set_title(f'{model_name}: Residual Plot', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Residuals', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title(f'{model_name}: Residual Distribution', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved plot to {output_path}")
        
        plt.close()
    
    def plot_feature_importance(self, model, feature_names, model_name, output_path=None, top_n=20):
        """
        Plot feature importance
        
        Args:
            model: Trained model
            feature_names (list): List of feature names
            model_name (str): Name of the model
            output_path (str): Path to save plot
            top_n (int): Number of top features to show
        """
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            self.logger.warning(f"Model {model_name} does not have feature importance")
            return
        
        # Create DataFrame
        feature_imp_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feature_imp_df, y='feature', x='importance', palette='viridis')
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'{model_name}: Top {top_n} Feature Importance', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved plot to {output_path}")
        
        plt.close()
    
    def plot_model_comparison(self, results_dict, output_path=None):
        """
        Plot comparison of multiple models
        
        Args:
            results_dict (dict): Dictionary with model results
            output_path (str): Path to save plot
        """
        # Prepare data
        models = []
        rmse_vals = []
        mae_vals = []
        r2_vals = []
        
        for model_name, results in results_dict.items():
            models.append(model_name)
            rmse_vals.append(results['val_metrics']['RMSE'])
            mae_vals.append(results['val_metrics']['MAE'])
            r2_vals.append(results['val_metrics']['R2'])
        
        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # RMSE
        axes[0].barh(models, rmse_vals, color='skyblue', edgecolor='black')
        axes[0].set_xlabel('RMSE', fontsize=12)
        axes[0].set_title('Model Comparison: RMSE', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='x')
        
        # MAE
        axes[1].barh(models, mae_vals, color='lightcoral', edgecolor='black')
        axes[1].set_xlabel('MAE', fontsize=12)
        axes[1].set_title('Model Comparison: MAE', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='x')
        
        # R2
        axes[2].barh(models, r2_vals, color='lightgreen', edgecolor='black')
        axes[2].set_xlabel('R² Score', fontsize=12)
        axes[2].set_title('Model Comparison: R²', fontsize=14, fontweight='bold')
        axes[2].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved plot to {output_path}")
        
        plt.close()
    
    def plot_prediction_error_distribution(self, y_true, y_pred, model_name, output_path=None):
        """
        Plot prediction error distribution
        
        Args:
            y_true: True values
            y_pred: Predicted values
            model_name (str): Name of the model
            output_path (str): Path to save plot
        """
        errors = y_true - y_pred
        percentage_errors = (errors / y_true) * 100
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Absolute error distribution
        axes[0].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
        axes[0].axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
        axes[0].set_xlabel('Prediction Error', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title(f'{model_name}: Error Distribution', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Percentage error distribution
        axes[1].hist(percentage_errors, bins=50, edgecolor='black', alpha=0.7, color='lightcoral')
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2, label='Zero Error')
        axes[1].set_xlabel('Percentage Error (%)', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title(f'{model_name}: Percentage Error Distribution', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Saved plot to {output_path}")
        
        plt.close()
    
    def generate_evaluation_report(self, model, X_test, y_test, model_name, feature_names, output_dir):
        """
        Generate comprehensive evaluation report for a model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name (str): Name of the model
            feature_names (list): List of feature names
            output_dir (str): Directory to save outputs
        """
        self.logger.info(f"Generating evaluation report for {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred)
        
        # Print metrics
        self.logger.info(f"\n{model_name} Test Set Performance:")
        for metric_name, value in metrics.items():
            self.logger.info(f"{metric_name}: {value:.4f}")
        
        # Generate plots
        plots_dir = os.path.join(output_dir, 'plots', model_name.lower())
        
        # Actual vs Predicted
        self.plot_actual_vs_predicted(
            y_test, y_pred, model_name,
            os.path.join(plots_dir, 'actual_vs_predicted.png')
        )
        
        # Residuals
        self.plot_residuals(
            y_test, y_pred, model_name,
            os.path.join(plots_dir, 'residuals.png')
        )
        
        # Feature importance
        self.plot_feature_importance(
            model, feature_names, model_name,
            os.path.join(plots_dir, 'feature_importance.png')
        )
        
        # Error distribution
        self.plot_prediction_error_distribution(
            y_test, y_pred, model_name,
            os.path.join(plots_dir, 'error_distribution.png')
        )
        
        self.logger.info(f"Evaluation report generated for {model_name}")
        
        return metrics, y_pred


if __name__ == "__main__":
    # Test the module
    from src.utils import load_config, load_model
    from src.data_ingestion import DataIngestion
    from src.feature_engineering import FeatureEngineer
    from src.data_preprocessing import DataPreprocessor
    
    config = load_config('config/config.yaml')
    
    # Load data
    ingestion = DataIngestion(config)
    _, _, test_df = ingestion.run()
    
    # Engineer features
    engineer = FeatureEngineer(config)
    test_df = engineer.create_all_features(test_df)
    
    # Preprocess
    preprocessor = DataPreprocessor(config)
    X_test, y_test = preprocessor.preprocess(test_df, fit=False)
    
    # Load a trained model (example)
    # model = load_model('models/xgboost_model.pkl')
    
    # Evaluate
    # evaluator = ModelEvaluator(config)
    # metrics, predictions = evaluator.generate_evaluation_report(
    #     model, X_test, y_test, 'XGBoost', X_test.columns.tolist(), 'outputs'
    # )
