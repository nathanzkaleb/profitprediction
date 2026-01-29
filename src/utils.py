"""
Utility functions for the ML pipeline
"""

import os
import yaml
import json
import logging
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path


def setup_logger(name, log_file=None, level=logging.INFO):
    """
    Set up logger with console and file handlers
    
    Args:
        name (str): Logger name
        log_file (str): Path to log file
        level: Logging level
        
    Returns:
        logging.Logger: Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(console_format)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path='config/config.yaml'):
    """
    Load configuration from YAML file
    
    Args:
        config_path (str): Path to config file
        
    Returns:
        dict: Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_model(model, filepath, metadata=None):
    """
    Save model to disk with optional metadata
    
    Args:
        model: Model object to save
        filepath (str): Path to save model
        metadata (dict): Optional metadata to save
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    # Save model
    joblib.dump(model, filepath)
    
    # Save metadata if provided
    if metadata:
        metadata_path = filepath.replace('.pkl', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=4, default=str)
    
    return filepath


def load_model(filepath):
    """
    Load model from disk
    
    Args:
        filepath (str): Path to model file
        
    Returns:
        Loaded model object
    """
    return joblib.load(filepath)


def create_directory_structure(base_dir):
    """
    Create necessary directory structure for the project
    
    Args:
        base_dir (str): Base directory path
    """
    dirs = [
        'data/processed',
        'models',
        'outputs/plots',
        'outputs/reports',
        'outputs/predictions',
        'logs',
        'notebooks'
    ]
    
    for dir_path in dirs:
        full_path = os.path.join(base_dir, dir_path)
        os.makedirs(full_path, exist_ok=True)


def save_dataframe(df, filepath, index=False):
    """
    Save DataFrame to CSV
    
    Args:
        df (pd.DataFrame): DataFrame to save
        filepath (str): Path to save file
        index (bool): Whether to save index
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=index)


def load_dataframe(filepath):
    """
    Load DataFrame from CSV
    
    Args:
        filepath (str): Path to CSV file
        
    Returns:
        pd.DataFrame: Loaded DataFrame
    """
    return pd.read_csv(filepath)


def get_timestamp():
    """
    Get current timestamp as string
    
    Returns:
        str: Timestamp in YYYYMMDD_HHMMSS format
    """
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression metrics
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        dict: Dictionary of metrics
    """
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # MAPE (handling division by zero)
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true != 0, y_true, 1))) * 100
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape
    }


def print_metrics(metrics, model_name='Model'):
    """
    Print metrics in a formatted way
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
    """
    print(f"\n{'='*50}")
    print(f"{model_name} Performance Metrics")
    print(f"{'='*50}")
    for metric_name, value in metrics.items():
        print(f"{metric_name:15s}: {value:>12.4f}")
    print(f"{'='*50}\n")


def compare_models(results_dict):
    """
    Compare multiple models and return sorted by performance
    
    Args:
        results_dict (dict): Dictionary with model names as keys and metrics as values
        
    Returns:
        pd.DataFrame: Comparison DataFrame sorted by R2 score
    """
    df = pd.DataFrame(results_dict).T
    df = df.sort_values('R2', ascending=False)
    return df
