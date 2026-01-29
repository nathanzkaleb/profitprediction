"""
Model Prediction Module
Handles predictions on new data
"""

import pandas as pd
import numpy as np
from src.utils import setup_logger, load_model, save_dataframe
import os


class ModelPredictor:
    """
    Class for making predictions with trained models
    """
    
    def __init__(self, config, logger=None):
        """
        Initialize ModelPredictor
        
        Args:
            config (dict): Configuration dictionary
            logger: Logger object
        """
        self.config = config
        self.logger = logger or setup_logger('ModelPredictor')
        self.model = None
        self.preprocessor = None
        self.feature_engineer = None
    
    def load_pipeline(self, model_path, preprocessor=None, feature_engineer=None):
        """
        Load trained model and preprocessing pipeline
        
        Args:
            model_path (str): Path to trained model
            preprocessor: Preprocessor object
            feature_engineer: Feature engineer object
        """
        self.logger.info(f"Loading model from {model_path}")
        self.model = load_model(model_path)
        self.preprocessor = preprocessor
        self.feature_engineer = feature_engineer
        self.logger.info("Model and pipeline loaded successfully")
    
    def predict(self, df):
        """
        Make predictions on new data
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            np.array: Predictions
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_pipeline() first.")
        
        self.logger.info("Making predictions...")
        
        # Feature engineering
        if self.feature_engineer:
            df = self.feature_engineer.create_all_features(df)
        
        # Preprocessing
        if self.preprocessor:
            X, _ = self.preprocessor.preprocess(df, fit=False)
        else:
            # Assume data is already preprocessed
            target_col = self.config['features']['target_column']
            if target_col in df.columns:
                X = df.drop(columns=[target_col])
            else:
                X = df
        
        # Make predictions
        predictions = self.model.predict(X)
        
        self.logger.info(f"Predictions completed. Shape: {predictions.shape}")
        
        return predictions
    
    def predict_and_save(self, input_path, output_path, include_input=True):
        """
        Make predictions on data from file and save results
        
        Args:
            input_path (str): Path to input CSV file
            output_path (str): Path to save predictions
            include_input (bool): Whether to include input features in output
        """
        self.logger.info(f"Loading data from {input_path}")
        df = pd.read_csv(input_path)
        
        # Make predictions
        predictions = self.predict(df)
        
        # Create output DataFrame
        if include_input:
            output_df = df.copy()
            output_df['Predicted_Profit'] = predictions
        else:
            output_df = pd.DataFrame({
                'Predicted_Profit': predictions
            })
        
        # If original data has actual profit, calculate error
        if 'Profit' in df.columns:
            output_df['Actual_Profit'] = df['Profit']
            output_df['Prediction_Error'] = output_df['Actual_Profit'] - output_df['Predicted_Profit']
            output_df['Absolute_Error'] = np.abs(output_df['Prediction_Error'])
            output_df['Percentage_Error'] = (output_df['Prediction_Error'] / output_df['Actual_Profit']) * 100
        
        # Save predictions
        save_dataframe(output_df, output_path)
        self.logger.info(f"Predictions saved to {output_path}")
        
        return output_df
    
    def batch_predict(self, data_dir, output_dir, file_pattern='*.csv'):
        """
        Make predictions on multiple files in a directory
        
        Args:
            data_dir (str): Directory containing input files
            output_dir (str): Directory to save predictions
            file_pattern (str): Pattern to match files
        """
        import glob
        
        files = glob.glob(os.path.join(data_dir, file_pattern))
        self.logger.info(f"Found {len(files)} files to process")
        
        for file_path in files:
            filename = os.path.basename(file_path)
            output_path = os.path.join(output_dir, f'predictions_{filename}')
            
            self.logger.info(f"Processing {filename}...")
            self.predict_and_save(file_path, output_path)
        
        self.logger.info("Batch prediction completed")


if __name__ == "__main__":
    # Test the module
    from src.utils import load_config
    from src.data_preprocessing import DataPreprocessor
    from src.feature_engineering import FeatureEngineer
    
    config = load_config('config/config.yaml')
    
    # Initialize preprocessor and feature engineer
    preprocessor = DataPreprocessor(config)
    preprocessor.load_preprocessors('models')
    
    feature_engineer = FeatureEngineer(config)
    
    # Initialize predictor
    predictor = ModelPredictor(config)
    predictor.load_pipeline('models/xgboost_model.pkl', preprocessor, feature_engineer)
    
    # Make predictions
    # predictions_df = predictor.predict_and_save(
    #     'data/processed/test.csv',
    #     'outputs/predictions/test_predictions.csv'
    # )
