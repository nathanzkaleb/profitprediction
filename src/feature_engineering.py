"""
Feature Engineering Module
Creates new features from raw data
"""

import pandas as pd
import numpy as np
from src.utils import setup_logger


class FeatureEngineer:
    """
    Class for feature engineering
    """
    
    def __init__(self, config, logger=None):
        """
        Initialize FeatureEngineer
        
        Args:
            config (dict): Configuration dictionary
            logger: Logger object
        """
        self.config = config
        self.logger = logger or setup_logger('FeatureEngineer')
        self.feature_names = []
    
    def create_date_features(self, df):
        """
        Create date-based features from Order Date
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with date features
        """
        self.logger.info("Creating date-based features...")
        
        date_col = self.config['features']['date_column']
        df = df.copy()
        
        # Convert to datetime
        df[date_col] = pd.to_datetime(df[date_col])
        
        # Extract date components
        df['year'] = df[date_col].dt.year
        df['month'] = df[date_col].dt.month
        df['day'] = df[date_col].dt.day
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['day_of_year'] = df[date_col].dt.dayofyear
        df['week_of_year'] = df[date_col].dt.isocalendar().week
        df['quarter'] = df[date_col].dt.quarter
        
        # Is weekend?
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Is month end/start?
        df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
        df['is_month_end'] = df[date_col].dt.is_month_end.astype(int)
        
        # Is quarter end/start?
        df['is_quarter_start'] = df[date_col].dt.is_quarter_start.astype(int)
        df['is_quarter_end'] = df[date_col].dt.is_quarter_end.astype(int)
        
        # Days since epoch (for trend analysis)
        df['days_since_epoch'] = (df[date_col] - pd.Timestamp('1970-01-01')).dt.days
        
        date_features = ['year', 'month', 'day', 'day_of_week', 'day_of_year', 
                        'week_of_year', 'quarter', 'is_weekend', 'is_month_start',
                        'is_month_end', 'is_quarter_start', 'is_quarter_end', 
                        'days_since_epoch']
        
        self.logger.info(f"Created {len(date_features)} date features")
        return df
    
    def create_interaction_features(self, df):
        """
        Create interaction features
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with interaction features
        """
        self.logger.info("Creating interaction features...")
        
        df = df.copy()
        
        # Price per unit (Sales / Quantity)
        df['price_per_unit'] = df['Sales'] / df['Quantity']
        
        # Profit margin (Profit / Sales)
        df['profit_margin'] = np.where(df['Sales'] != 0, df['Profit'] / df['Sales'], 0)
        
        # Profit per unit
        df['profit_per_unit'] = df['Profit'] / df['Quantity']
        
        # Sales volume categories
        df['sales_volume_category'] = pd.cut(
            df['Sales'], 
            bins=[0, 1000, 3000, 5000, np.inf],
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        
        # Quantity categories
        df['quantity_category'] = pd.cut(
            df['Quantity'],
            bins=[0, 2, 5, 8, np.inf],
            labels=['Small', 'Medium', 'Large', 'Bulk']
        )
        
        interaction_features = ['price_per_unit', 'profit_margin', 'profit_per_unit',
                               'sales_volume_category', 'quantity_category']
        
        self.logger.info(f"Created {len(interaction_features)} interaction features")
        return df
    
    def create_aggregated_features(self, df):
        """
        Create aggregated features (e.g., product-level, category-level statistics)
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with aggregated features
        """
        self.logger.info("Creating aggregated features...")
        
        df = df.copy()
        
        # Product-level aggregations
        product_agg = df.groupby('Product Name').agg({
            'Sales': ['mean', 'std'],
            'Profit': ['mean', 'std'],
            'Quantity': 'mean'
        }).reset_index()
        
        product_agg.columns = ['Product Name', 'product_avg_sales', 'product_std_sales',
                               'product_avg_profit', 'product_std_profit', 'product_avg_quantity']
        
        df = df.merge(product_agg, on='Product Name', how='left')
        
        # Category-level aggregations
        category_agg = df.groupby('Category').agg({
            'Sales': ['mean', 'std'],
            'Profit': ['mean', 'std']
        }).reset_index()
        
        category_agg.columns = ['Category', 'category_avg_sales', 'category_std_sales',
                                'category_avg_profit', 'category_std_profit']
        
        df = df.merge(category_agg, on='Category', how='left')
        
        # Region-level aggregations
        region_agg = df.groupby('Region').agg({
            'Sales': ['mean', 'std'],
            'Profit': ['mean', 'std']
        }).reset_index()
        
        region_agg.columns = ['Region', 'region_avg_sales', 'region_std_sales',
                             'region_avg_profit', 'region_std_profit']
        
        df = df.merge(region_agg, on='Region', how='left')
        
        # Fill NaN values in std columns with 0
        std_columns = [col for col in df.columns if 'std' in col]
        df[std_columns] = df[std_columns].fillna(0)
        
        self.logger.info("Created aggregated features for Product, Category, and Region")
        return df
    
    def create_all_features(self, df):
        """
        Create all features
        
        Args:
            df (pd.DataFrame): Input DataFrame
            
        Returns:
            pd.DataFrame: DataFrame with all engineered features
        """
        self.logger.info("Starting feature engineering...")
        
        df = df.copy()
        
        # Create date features
        if self.config['features']['create_date_features']:
            df = self.create_date_features(df)
        
        # Create interaction features
        if self.config['features']['create_interaction_features']:
            df = self.create_interaction_features(df)
        
        # Create aggregated features
        df = self.create_aggregated_features(df)
        
        self.logger.info(f"Feature engineering completed. Total columns: {len(df.columns)}")
        
        return df
    
    def get_feature_names(self, df):
        """
        Get list of all feature column names (excluding target and ID columns)
        
        Args:
            df (pd.DataFrame): DataFrame with features
            
        Returns:
            list: List of feature column names
        """
        target_col = self.config['features']['target_column']
        date_col = self.config['features']['date_column']
        
        exclude_cols = [target_col, date_col]
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        return feature_cols


if __name__ == "__main__":
    # Test the module
    from src.utils import load_config
    from src.data_ingestion import DataIngestion
    
    config = load_config('config/config.yaml')
    
    # Load data
    ingestion = DataIngestion(config)
    train_df, val_df, test_df = ingestion.run()
    
    # Engineer features
    engineer = FeatureEngineer(config)
    train_df_fe = engineer.create_all_features(train_df)
    
    print(f"\nOriginal columns: {len(train_df.columns)}")
    print(f"After feature engineering: {len(train_df_fe.columns)}")
    print(f"\nNew columns:\n{train_df_fe.columns.tolist()}")
