"""
Model Training Module
Handles training of multiple ML models with hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from src.utils import setup_logger, save_model, calculate_metrics, print_metrics
import time


class ModelTrainer:
    """
    Class for training ML models
    """
    
    def __init__(self, config, logger=None):
        """
        Initialize ModelTrainer
        
        Args:
            config (dict): Configuration dictionary
            logger: Logger object
        """
        self.config = config
        self.logger = logger or setup_logger('ModelTrainer')
        self.models = {}
        self.best_models = {}
        self.results = {}
    
    def get_base_models(self):
        """
        Get base models based on configuration
        
        Returns:
            dict: Dictionary of model objects
        """
        models = {}
        model_config = self.config['models']
        
        if model_config['linear_regression']['enabled']:
            models['LinearRegression'] = LinearRegression()
        
        if model_config['ridge']['enabled']:
            models['Ridge'] = Ridge()
        
        if model_config['lasso']['enabled']:
            models['Lasso'] = Lasso()
        
        if model_config['random_forest']['enabled']:
            models['RandomForest'] = RandomForestRegressor(random_state=42, n_jobs=-1)
        
        if model_config['xgboost']['enabled']:
            models['XGBoost'] = XGBRegressor(random_state=42, n_jobs=-1)
        
        if model_config['lightgbm']['enabled']:
            models['LightGBM'] = LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1)
        
        if model_config['catboost']['enabled']:
            models['CatBoost'] = CatBoostRegressor(random_state=42, verbose=0)
        
        return models
    
    def get_param_grid(self, model_name):
        """
        Get parameter grid for hyperparameter tuning
        
        Args:
            model_name (str): Name of the model
            
        Returns:
            dict: Parameter grid
        """
        model_config = self.config['models']
        
        param_grids = {
            'Ridge': model_config['ridge']['params'],
            'Lasso': model_config['lasso']['params'],
            'RandomForest': model_config['random_forest']['params'],
            'XGBoost': model_config['xgboost']['params'],
            'LightGBM': model_config['lightgbm']['params'],
            'CatBoost': model_config['catboost']['params']
        }
        
        return param_grids.get(model_name, {})
    
    def train_model(self, model, X_train, y_train, model_name):
        """
        Train a single model
        
        Args:
            model: Model object
            X_train: Training features
            y_train: Training target
            model_name (str): Name of the model
            
        Returns:
            Trained model
        """
        self.logger.info(f"Training {model_name}...")
        start_time = time.time()
        
        model.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        self.logger.info(f"{model_name} training completed in {training_time:.2f} seconds")
        
        return model
    
    def tune_hyperparameters(self, model, X_train, y_train, model_name):
        """
        Tune hyperparameters for a model
        
        Args:
            model: Model object
            X_train: Training features
            y_train: Training target
            model_name (str): Name of the model
            
        Returns:
            Best model after tuning
        """
        param_grid = self.get_param_grid(model_name)
        
        if not param_grid:
            self.logger.info(f"No hyperparameter tuning for {model_name}")
            return self.train_model(model, X_train, y_train, model_name)
        
        self.logger.info(f"Tuning hyperparameters for {model_name}...")
        start_time = time.time()
        
        tuning_method = self.config['tuning']['method']
        cv_folds = self.config['tuning']['cv_folds']
        scoring = self.config['tuning']['scoring']
        
        if tuning_method == 'grid':
            search = GridSearchCV(
                model,
                param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1,
                verbose=1
            )
        else:  # randomized
            n_iter = self.config['tuning']['n_iter']
            search = RandomizedSearchCV(
                model,
                param_grid,
                n_iter=n_iter,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1,
                random_state=42,
                verbose=1
            )
        
        search.fit(X_train, y_train)
        
        tuning_time = time.time() - start_time
        self.logger.info(f"Hyperparameter tuning completed in {tuning_time:.2f} seconds")
        self.logger.info(f"Best parameters: {search.best_params_}")
        self.logger.info(f"Best cross-validation score: {-search.best_score_:.4f}")
        
        return search.best_estimator_
    
    def evaluate_model(self, model, X, y, dataset_name=''):
        """
        Evaluate model performance
        
        Args:
            model: Trained model
            X: Features
            y: Target
            dataset_name (str): Name of dataset (train/val/test)
            
        Returns:
            dict: Evaluation metrics
        """
        y_pred = model.predict(X)
        metrics = calculate_metrics(y, y_pred)
        
        if dataset_name:
            self.logger.info(f"{dataset_name} Metrics:")
            print_metrics(metrics, dataset_name)
        
        return metrics
    
    def train_all_models(self, X_train, y_train, X_val, y_val):
        """
        Train all models
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            dict: Dictionary of trained models and results
        """
        self.logger.info("="*70)
        self.logger.info("Starting model training pipeline...")
        self.logger.info("="*70)
        
        models = self.get_base_models()
        
        for model_name, model in models.items():
            self.logger.info(f"\n{'='*70}")
            self.logger.info(f"Training {model_name}")
            self.logger.info(f"{'='*70}")
            
            # Train with hyperparameter tuning
            trained_model = self.tune_hyperparameters(model, X_train, y_train, model_name)
            
            # Evaluate on training set
            train_metrics = self.evaluate_model(trained_model, X_train, y_train, 'Training')
            
            # Evaluate on validation set
            val_metrics = self.evaluate_model(trained_model, X_val, y_val, 'Validation')
            
            # Store results
            self.best_models[model_name] = trained_model
            self.results[model_name] = {
                'train_metrics': train_metrics,
                'val_metrics': val_metrics
            }
        
        self.logger.info(f"\n{'='*70}")
        self.logger.info("Model training completed!")
        self.logger.info(f"{'='*70}")
        
        return self.best_models, self.results
    
    def get_best_model(self, metric='R2'):
        """
        Get the best performing model based on validation metric
        
        Args:
            metric (str): Metric to use for comparison
            
        Returns:
            tuple: (best_model_name, best_model)
        """
        best_score = -np.inf
        best_model_name = None
        
        for model_name, results in self.results.items():
            score = results['val_metrics'][metric]
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        self.logger.info(f"\nBest model: {best_model_name} with {metric}={best_score:.4f}")
        
        return best_model_name, self.best_models[best_model_name]
    
    def save_all_models(self, output_dir):
        """
        Save all trained models
        
        Args:
            output_dir (str): Directory to save models
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for model_name, model in self.best_models.items():
            filepath = os.path.join(output_dir, f'{model_name.lower()}_model.pkl')
            metadata = self.results[model_name]
            save_model(model, filepath, metadata)
            self.logger.info(f"Saved {model_name} to {filepath}")
    
    def create_results_summary(self):
        """
        Create a summary DataFrame of all model results
        
        Returns:
            pd.DataFrame: Summary of all model performances
        """
        summary_data = []
        
        for model_name, results in self.results.items():
            row = {
                'Model': model_name,
                'Train_RMSE': results['train_metrics']['RMSE'],
                'Train_MAE': results['train_metrics']['MAE'],
                'Train_R2': results['train_metrics']['R2'],
                'Train_MAPE': results['train_metrics']['MAPE'],
                'Val_RMSE': results['val_metrics']['RMSE'],
                'Val_MAE': results['val_metrics']['MAE'],
                'Val_R2': results['val_metrics']['R2'],
                'Val_MAPE': results['val_metrics']['MAPE']
            }
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('Val_R2', ascending=False)
        
        return summary_df


if __name__ == "__main__":
    # Test the module
    from src.utils import load_config
    from src.data_ingestion import DataIngestion
    from src.feature_engineering import FeatureEngineer
    from src.data_preprocessing import DataPreprocessor
    
    config = load_config('config/config.yaml')
    
    # Load data
    ingestion = DataIngestion(config)
    train_df, val_df, test_df = ingestion.run()
    
    # Engineer features
    engineer = FeatureEngineer(config)
    train_df = engineer.create_all_features(train_df)
    val_df = engineer.create_all_features(val_df)
    
    # Preprocess
    preprocessor = DataPreprocessor(config)
    X_train, y_train = preprocessor.preprocess(train_df, fit=True)
    X_val, y_val = preprocessor.preprocess(val_df, fit=False)
    
    # Train models
    trainer = ModelTrainer(config)
    models, results = trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    # Get summary
    summary = trainer.create_results_summary()
    print("\nModel Performance Summary:")
    print(summary)
