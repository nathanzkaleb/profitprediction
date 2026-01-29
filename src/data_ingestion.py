"""
Data Ingestion Module
Handles loading, validation, and initial data splitting
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src.utils import setup_logger, save_dataframe
import os


class DataIngestion:
    """
    Class for data ingestion and initial validation
    """
    
    def __init__(self, config, logger=None):
        """
        Initialize DataIngestion
        
        Args:
            config (dict): Configuration dictionary
            logger: Logger object
        """
        self.config = config
        self.logger = logger or setup_logger('DataIngestion')
        
    def load_data(self, filepath=None):
        """
        Load data from CSV file
        
        Args:
            filepath (str): Path to CSV file
            
        Returns:
            pd.DataFrame: Loaded DataFrame
        """
        if filepath is None:
            filepath = self.config['data']['raw_data_path']
        
        self.logger.info(f"Loading data from {filepath}")
        
        try:
            df = pd.read_csv(filepath)
            self.logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise
    
    def validate_data(self, df):
        """
        Validate data schema and content
        
        Args:
            df (pd.DataFrame): DataFrame to validate
            
        Returns:
            bool: True if validation passes
        """
        self.logger.info("Validating data...")
        
        # Check required columns
        required_columns = ['Order Date', 'Product Name', 'Category', 
                          'Region', 'Quantity', 'Sales', 'Profit']
        
        missing_columns = set(required_columns) - set(df.columns)
        if missing_columns:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        # Check for empty DataFrame
        if df.empty:
            self.logger.error("DataFrame is empty")
            return False
        
        # Check data types
        self.logger.info("\nData Types:")
        self.logger.info(f"\n{df.dtypes}")
        
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.any():
            self.logger.warning(f"\nMissing values found:\n{missing_values[missing_values > 0]}")
        else:
            self.logger.info("No missing values found")
        
        # Basic statistics
        self.logger.info("\nBasic Statistics:")
        self.logger.info(f"\n{df.describe()}")
        
        # Check target variable
        target_col = self.config['features']['target_column']
        if target_col not in df.columns:
            self.logger.error(f"Target column '{target_col}' not found")
            return False
        
        self.logger.info("Data validation completed successfully")
        return True
    
    def split_data(self, df):
        """
        Split data into train, validation, and test sets
        
        Args:
            df (pd.DataFrame): DataFrame to split
            
        Returns:
            tuple: (train_df, val_df, test_df)
        """
        self.logger.info("Splitting data into train, validation, and test sets...")
        
        test_size = self.config['data']['train_test_split']
        val_size = self.config['data']['validation_split']
        random_state = self.config['data']['random_state']
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, 
            test_size=test_size, 
            random_state=random_state
        )
        
        # Second split: train vs val
        val_ratio = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_ratio,
            random_state=random_state
        )
        
        self.logger.info(f"Train set size: {len(train_df)} ({len(train_df)/len(df)*100:.1f}%)")
        self.logger.info(f"Validation set size: {len(val_df)} ({len(val_df)/len(df)*100:.1f}%)")
        self.logger.info(f"Test set size: {len(test_df)} ({len(test_df)/len(df)*100:.1f}%)")
        
        return train_df, val_df, test_df
    
    def save_splits(self, train_df, val_df, test_df):
        """
        Save train, validation, and test splits to CSV
        
        Args:
            train_df (pd.DataFrame): Training data
            val_df (pd.DataFrame): Validation data
            test_df (pd.DataFrame): Test data
        """
        processed_path = self.config['data']['processed_data_path']
        os.makedirs(processed_path, exist_ok=True)
        
        train_path = os.path.join(processed_path, 'train.csv')
        val_path = os.path.join(processed_path, 'val.csv')
        test_path = os.path.join(processed_path, 'test.csv')
        
        save_dataframe(train_df, train_path)
        save_dataframe(val_df, val_path)
        save_dataframe(test_df, test_path)
        
        self.logger.info(f"Data splits saved to {processed_path}")
    
    def run(self):
        """
        Run the complete data ingestion pipeline
        
        Returns:
            tuple: (train_df, val_df, test_df)
        """
        self.logger.info("Starting data ingestion pipeline...")
        
        # Load data
        df = self.load_data()
        
        # Validate data
        if not self.validate_data(df):
            raise ValueError("Data validation failed")
        
        # Split data
        train_df, val_df, test_df = self.split_data(df)
        
        # Save splits
        self.save_splits(train_df, val_df, test_df)
        
        self.logger.info("Data ingestion pipeline completed successfully")
        
        return train_df, val_df, test_df


if __name__ == "__main__":
    # Test the module
    from src.utils import load_config
    
    config = load_config('config/config.yaml')
    ingestion = DataIngestion(config)
    train_df, val_df, test_df = ingestion.run()
