"""
Quick Example Script
Demonstrates how to use individual components of the pipeline
"""

import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import load_config, setup_logger
from src.data_ingestion import DataIngestion
from src.feature_engineering import FeatureEngineer
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator


def example_1_data_exploration():
    """
    Example 1: Load and explore the data
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: DATA EXPLORATION")
    print("="*70)
    
    config = load_config('config/config.yaml')
    ingestion = DataIngestion(config)
    
    # Load data
    df = ingestion.load_data()
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nBasic statistics:")
    print(df.describe())
    
    # Check for missing values
    print(f"\nMissing values:")
    print(df.isnull().sum())


def example_2_feature_engineering():
    """
    Example 2: Perform feature engineering
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: FEATURE ENGINEERING")
    print("="*70)
    
    config = load_config('config/config.yaml')
    
    # Load data
    ingestion = DataIngestion(config)
    train_df, _, _ = ingestion.run()
    
    # Engineer features
    engineer = FeatureEngineer(config)
    train_df_fe = engineer.create_all_features(train_df)
    
    print(f"\nOriginal columns: {len(train_df.columns)}")
    print(f"After feature engineering: {len(train_df_fe.columns)}")
    print(f"\nNew columns created:")
    new_cols = set(train_df_fe.columns) - set(train_df.columns)
    for col in sorted(new_cols):
        print(f"  - {col}")


def example_3_train_single_model():
    """
    Example 3: Train a single model
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: TRAIN SINGLE MODEL (XGBoost)")
    print("="*70)
    
    from xgboost import XGBRegressor
    from src.utils import calculate_metrics, print_metrics
    
    config = load_config('config/config.yaml')
    
    # Prepare data
    ingestion = DataIngestion(config)
    train_df, val_df, _ = ingestion.run()
    
    engineer = FeatureEngineer(config)
    train_df = engineer.create_all_features(train_df)
    val_df = engineer.create_all_features(val_df)
    
    preprocessor = DataPreprocessor(config)
    X_train, y_train = preprocessor.preprocess(train_df, fit=True)
    X_val, y_val = preprocessor.preprocess(val_df, fit=False)
    
    # Train XGBoost
    print("\nTraining XGBoost model...")
    model = XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_val)
    metrics = calculate_metrics(y_val, y_pred)
    print_metrics(metrics, "XGBoost Validation")


def example_4_compare_models():
    """
    Example 4: Compare multiple models
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: COMPARE MULTIPLE MODELS")
    print("="*70)
    
    config = load_config('config/config.yaml')
    
    # Prepare data
    ingestion = DataIngestion(config)
    train_df, val_df, _ = ingestion.run()
    
    engineer = FeatureEngineer(config)
    train_df = engineer.create_all_features(train_df)
    val_df = engineer.create_all_features(val_df)
    
    preprocessor = DataPreprocessor(config)
    X_train, y_train = preprocessor.preprocess(train_df, fit=True)
    X_val, y_val = preprocessor.preprocess(val_df, fit=False)
    
    # Train models
    trainer = ModelTrainer(config)
    models, results = trainer.train_all_models(X_train, y_train, X_val, y_val)
    
    # Show summary
    summary = trainer.create_results_summary()
    print("\nModel Comparison:")
    print(summary)
    
    # Get best model
    best_model_name, best_model = trainer.get_best_model()
    print(f"\nBest Model: {best_model_name}")


def example_5_visualizations():
    """
    Example 5: Generate visualizations
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: GENERATE VISUALIZATIONS")
    print("="*70)
    
    from xgboost import XGBRegressor
    
    config = load_config('config/config.yaml')
    
    # Prepare data
    ingestion = DataIngestion(config)
    train_df, _, test_df = ingestion.run()
    
    engineer = FeatureEngineer(config)
    train_df = engineer.create_all_features(train_df)
    test_df = engineer.create_all_features(test_df)
    
    preprocessor = DataPreprocessor(config)
    X_train, y_train = preprocessor.preprocess(train_df, fit=True)
    X_test, y_test = preprocessor.preprocess(test_df, fit=False)
    
    # Train model
    model = XGBRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    
    # Generate evaluation plots
    evaluator = ModelEvaluator(config)
    metrics, predictions = evaluator.generate_evaluation_report(
        model, X_test, y_test, 'XGBoost', X_test.columns.tolist(), 'outputs'
    )
    
    print("\nVisualization files created in outputs/plots/xgboost/")
    print("  - actual_vs_predicted.png")
    print("  - residuals.png")
    print("  - feature_importance.png")
    print("  - error_distribution.png")


def main():
    """
    Run all examples
    """
    print("\n" + "="*70)
    print("E-COMMERCE PROFIT PREDICTION - USAGE EXAMPLES")
    print("="*70)
    
    examples = [
        ("Data Exploration", example_1_data_exploration),
        ("Feature Engineering", example_2_feature_engineering),
        ("Train Single Model", example_3_train_single_model),
        ("Compare Models", example_4_compare_models),
        ("Generate Visualizations", example_5_visualizations),
    ]
    
    print("\nAvailable examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"{i}. {name}")
    print("0. Run all examples")
    
    choice = input("\nSelect an example to run (0-5): ").strip()
    
    if choice == '0':
        for name, func in examples:
            try:
                func()
            except Exception as e:
                print(f"\nError in {name}: {str(e)}")
    elif choice.isdigit() and 1 <= int(choice) <= len(examples):
        try:
            examples[int(choice) - 1][1]()
        except Exception as e:
            print(f"\nError: {str(e)}")
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
