"""
Data Preprocessing Module
Handles data cleaning, encoding, and scaling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from src.utils import setup_logger, save_model
import joblib
import os


class DataPreprocessor:
    """
    Class for data preprocessing
    """
    
    def __init__(self, config, logger=None):
        """
        Initialize DataPreprocessor
        
        Args:
            config (dict): Configuration dictionary
            logger: Logger object
        """
        self.config = config
        self.logger = logger or setup_logger('DataPreprocessor')
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_names = []
    
    def handle_missing_values(self, df, strategy='median'):
        """
        Handle missing values in the dataset
        
        Args:
            df (pd.DataFrame): Input DataFrame
            strategy (str): Imputation strategy
            
        Returns:
            pd.DataFrame: DataFrame with no missing values
        """
        self.logger.info(f"Handling missing values using strategy: {strategy}")
        
        df = df.copy()
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.any():
            self.logger.info(f"Missing values found:\n{missing[missing > 0]}")
            
            # Numerical columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                self.imputers['numeric'] = SimpleImputer(strategy=strategy)
                df[numeric_cols] = self.imputers['numeric'].fit_transform(df[numeric_cols])
            
            # Categorical columns
            categorical_cols = df.select_dtypes(include=['object', 'category']).columns
            if len(categorical_cols) > 0:
                self.imputers['categorical'] = SimpleImputer(strategy='most_frequent')
                df[categorical_cols] = self.imputers['categorical'].fit_transform(df[categorical_cols])
        else:
            self.logger.info("No missing values found")
        
        return df
    
    def handle_outliers(self, df, columns, method='iqr', threshold=3):
        """
        Handle outliers in specified columns
        
        Args:
            df (pd.DataFrame): Input DataFrame
            columns (list): List of columns to check for outliers
            method (str): Method to use ('iqr' or 'zscore')
            threshold (float): Threshold for outlier detection
            
        Returns:
            pd.DataFrame: DataFrame with outliers handled
        """
        self.logger.info(f"Handling outliers using {method} method")
        
        df = df.copy()
        outlier_count = 0
        
        for col in columns:
            if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
                continue
            
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                outlier_count += outliers.sum()
                
                # Cap outliers
                df.loc[df[col] < lower_bound, col] = lower_bound
                df.loc[df[col] > upper_bound, col] = upper_bound
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers = z_scores > threshold
                outlier_count += outliers.sum()
                
                # Cap outliers
                median = df[col].median()
                df.loc[outliers, col] = median
        
        self.logger.info(f"Handled {outlier_count} outliers")
        return df
    
    def encode_categorical_features(self, df, categorical_cols, method='onehot', fit=True):
        """
        Encode categorical features
        
        Args:
            df (pd.DataFrame): Input DataFrame
            categorical_cols (list): List of categorical columns
            method (str): Encoding method ('onehot', 'label')
            fit (bool): Whether to fit encoder (True for train, False for test)
            
        Returns:
            pd.DataFrame: DataFrame with encoded features
        """
        self.logger.info(f"Encoding categorical features using {method} method")
        
        df = df.copy()
        
        for col in categorical_cols:
            if col not in df.columns:
                continue
            
            if method == 'onehot':
                if fit:
                    # Get dummies and save column names
                    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                    self.encoders[col] = dummies.columns.tolist()
                    df = pd.concat([df.drop(col, axis=1), dummies], axis=1)
                else:
                    # Use saved column names
                    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                    # Ensure all columns from training exist
                    for encoded_col in self.encoders[col]:
                        if encoded_col not in dummies.columns:
                            dummies[encoded_col] = 0
                    # Keep only columns from training
                    dummies = dummies[self.encoders[col]]
                    df = pd.concat([df.drop(col, axis=1), dummies], axis=1)
                    
            elif method == 'label':
                if fit:
                    self.encoders[col] = LabelEncoder()
                    df[col] = self.encoders[col].fit_transform(df[col].astype(str))
                else:
                    # Handle unseen categories
                    df[col] = df[col].astype(str).apply(
                        lambda x: x if x in self.encoders[col].classes_ else self.encoders[col].classes_[0]
                    )
                    df[col] = self.encoders[col].transform(df[col])
        
        return df
    
    def scale_numerical_features(self, df, numerical_cols, method='standard', fit=True):
        """
        Scale numerical features
        
        Args:
            df (pd.DataFrame): Input DataFrame
            numerical_cols (list): List of numerical columns
            method (str): Scaling method ('standard', 'minmax', 'robust')
            fit (bool): Whether to fit scaler (True for train, False for test)
            
        Returns:
            pd.DataFrame: DataFrame with scaled features
        """
        self.logger.info(f"Scaling numerical features using {method} method")
        
        df = df.copy()
        
        # Select only columns that exist in df
        cols_to_scale = [col for col in numerical_cols if col in df.columns]
        
        if len(cols_to_scale) == 0:
            self.logger.warning("No numerical columns to scale")
            return df
        
        if fit:
            # Choose scaler
            if method == 'standard':
                self.scalers['scaler'] = StandardScaler()
            elif method == 'minmax':
                self.scalers['scaler'] = MinMaxScaler()
            elif method == 'robust':
                self.scalers['scaler'] = RobustScaler()
            
            # Fit and transform
            df[cols_to_scale] = self.scalers['scaler'].fit_transform(df[cols_to_scale])
        else:
            # Transform only
            df[cols_to_scale] = self.scalers['scaler'].transform(df[cols_to_scale])
        
        return df
    
    def preprocess(self, df, fit=True):
        """
        Complete preprocessing pipeline
        
        Args:
            df (pd.DataFrame): Input DataFrame
            fit (bool): Whether to fit preprocessors (True for train, False for test)
            
        Returns:
            tuple: (X, y) where X is features and y is target
        """
        self.logger.info(f"Starting preprocessing (fit={fit})...")
        
        df = df.copy()
        
        # Handle missing values
        missing_strategy = self.config['preprocessing']['handle_missing']
        df = self.handle_missing_values(df, strategy=missing_strategy)
        
        # Handle outliers (only on training data)
        if fit and self.config['features']['handle_outliers']:
            numerical_features = self.config['features']['numerical_features']
            method = self.config['features']['outlier_method']
            threshold = self.config['features']['outlier_threshold']
            df = self.handle_outliers(df, numerical_features, method, threshold)
        
        # Separate features and target
        target_col = self.config['features']['target_column']
        y = df[target_col].copy()
        X = df.drop(columns=[target_col])
        
        # Drop date column if present
        date_col = self.config['features']['date_column']
        if date_col in X.columns:
            X = X.drop(columns=[date_col])
        
        # Encode categorical features
        categorical_features = self.config['features']['categorical_features']
        # Add categorical features created during feature engineering
        categorical_cols = [col for col in categorical_features if col in X.columns]
        categorical_cols += [col for col in X.columns if X[col].dtype == 'object' or X[col].dtype.name == 'category']
        categorical_cols = list(set(categorical_cols))  # Remove duplicates
        
        encoding_method = self.config['preprocessing']['encoding_method']
        X = self.encode_categorical_features(X, categorical_cols, method=encoding_method, fit=fit)
        
        # Scale numerical features
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        scaling_method = self.config['preprocessing']['scaling_method']
        X = self.scale_numerical_features(X, numerical_cols, method=scaling_method, fit=fit)
        
        if fit:
            self.feature_names = X.columns.tolist()
            self.logger.info(f"Final feature count: {len(self.feature_names)}")
        
        self.logger.info("Preprocessing completed")
        
        return X, y
    
    def save_preprocessors(self, output_dir):
        """
        Save all preprocessor objects
        
        Args:
            output_dir (str): Directory to save preprocessors
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save scalers
        for name, scaler in self.scalers.items():
            filepath = os.path.join(output_dir, f'{name}.pkl')
            joblib.dump(scaler, filepath)
        
        # Save encoders
        encoders_path = os.path.join(output_dir, 'encoders.pkl')
        joblib.dump(self.encoders, encoders_path)
        
        # Save feature names
        features_path = os.path.join(output_dir, 'feature_names.pkl')
        joblib.dump(self.feature_names, features_path)
        
        self.logger.info(f"Preprocessors saved to {output_dir}")
    
    def load_preprocessors(self, output_dir):
        """
        Load all preprocessor objects
        
        Args:
            output_dir (str): Directory containing preprocessors
        """
        # Load scalers
        scaler_path = os.path.join(output_dir, 'scaler.pkl')
        if os.path.exists(scaler_path):
            self.scalers['scaler'] = joblib.load(scaler_path)
        
        # Load encoders
        encoders_path = os.path.join(output_dir, 'encoders.pkl')
        if os.path.exists(encoders_path):
            self.encoders = joblib.load(encoders_path)
        
        # Load feature names
        features_path = os.path.join(output_dir, 'feature_names.pkl')
        if os.path.exists(features_path):
            self.feature_names = joblib.load(features_path)
        
        self.logger.info(f"Preprocessors loaded from {output_dir}")


if __name__ == "__main__":
    # Test the module
    from src.utils import load_config
    from src.data_ingestion import DataIngestion
    from src.feature_engineering import FeatureEngineer
    
    config = load_config('config/config.yaml')
    
    # Load and engineer features
    ingestion = DataIngestion(config)
    train_df, val_df, test_df = ingestion.run()
    
    engineer = FeatureEngineer(config)
    train_df = engineer.create_all_features(train_df)
    
    # Preprocess
    preprocessor = DataPreprocessor(config)
    X_train, y_train = preprocessor.preprocess(train_df, fit=True)
    
    print(f"\nX_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"\nFeature names: {X_train.columns.tolist()}")
