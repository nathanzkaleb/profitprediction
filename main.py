"""
Main Pipeline Orchestrator
Runs the complete end-to-end ML pipeline for e-commerce profit prediction
"""

import argparse
import os
import sys
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import load_config, setup_logger, create_directory_structure, get_timestamp
from src.data_ingestion import DataIngestion
from src.feature_engineering import FeatureEngineer
from src.data_preprocessing import DataPreprocessor
from src.model_training import ModelTrainer
from src.model_evaluation import ModelEvaluator
from src.model_prediction import ModelPredictor


class MLPipeline:
    """
    Complete ML Pipeline for E-commerce Profit Prediction
    """
    
    def __init__(self, config_path='config/config.yaml'):
        """
        Initialize ML Pipeline
        
        Args:
            config_path (str): Path to configuration file
        """
        # Load configuration
        self.config = load_config(config_path)
        
        # Setup logging
        log_dir = self.config['output']['logs_dir']
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f'pipeline_{get_timestamp()}.log')
        self.logger = setup_logger('MLPipeline', log_file)
        
        # Create directory structure
        create_directory_structure('.')
        
        self.logger.info("="*70)
        self.logger.info("E-COMMERCE PROFIT PREDICTION PIPELINE")
        self.logger.info("="*70)
        self.logger.info(f"Configuration loaded from: {config_path}")
        self.logger.info(f"Logs will be saved to: {log_file}")
    
    def run_data_ingestion(self):
        """
        Step 1: Data Ingestion
        
        Returns:
            tuple: (train_df, val_df, test_df)
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 1: DATA INGESTION")
        self.logger.info("="*70)
        
        ingestion = DataIngestion(self.config, self.logger)
        train_df, val_df, test_df = ingestion.run()
        
        return train_df, val_df, test_df
    
    def run_feature_engineering(self, train_df, val_df, test_df):
        """
        Step 2: Feature Engineering
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            
        Returns:
            tuple: (train_df_fe, val_df_fe, test_df_fe)
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 2: FEATURE ENGINEERING")
        self.logger.info("="*70)
        
        engineer = FeatureEngineer(self.config, self.logger)
        
        train_df_fe = engineer.create_all_features(train_df)
        val_df_fe = engineer.create_all_features(val_df)
        test_df_fe = engineer.create_all_features(test_df)
        
        return train_df_fe, val_df_fe, test_df_fe
    
    def run_preprocessing(self, train_df, val_df, test_df):
        """
        Step 3: Data Preprocessing
        
        Args:
            train_df: Training DataFrame
            val_df: Validation DataFrame
            test_df: Test DataFrame
            
        Returns:
            tuple: (X_train, y_train, X_val, y_val, X_test, y_test, preprocessor)
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 3: DATA PREPROCESSING")
        self.logger.info("="*70)
        
        preprocessor = DataPreprocessor(self.config, self.logger)
        
        # Fit on training data
        X_train, y_train = preprocessor.preprocess(train_df, fit=True)
        
        # Transform validation and test data
        X_val, y_val = preprocessor.preprocess(val_df, fit=False)
        X_test, y_test = preprocessor.preprocess(test_df, fit=False)
        
        # Save preprocessors
        models_dir = self.config['output']['models_dir']
        preprocessor.save_preprocessors(models_dir)
        
        return X_train, y_train, X_val, y_val, X_test, y_test, preprocessor
    
    def run_model_training(self, X_train, y_train, X_val, y_val):
        """
        Step 4: Model Training
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features
            y_val: Validation target
            
        Returns:
            tuple: (trainer, models, results)
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 4: MODEL TRAINING")
        self.logger.info("="*70)
        
        trainer = ModelTrainer(self.config, self.logger)
        models, results = trainer.train_all_models(X_train, y_train, X_val, y_val)
        
        # Save all models
        models_dir = self.config['output']['models_dir']
        trainer.save_all_models(models_dir)
        
        # Print results summary
        summary = trainer.create_results_summary()
        self.logger.info("\n" + "="*70)
        self.logger.info("MODEL PERFORMANCE SUMMARY")
        self.logger.info("="*70)
        self.logger.info(f"\n{summary.to_string()}")
        
        # Save summary to file
        reports_dir = self.config['output']['reports_dir']
        os.makedirs(reports_dir, exist_ok=True)
        summary_path = os.path.join(reports_dir, f'model_summary_{get_timestamp()}.csv')
        summary.to_csv(summary_path, index=False)
        self.logger.info(f"\nModel summary saved to: {summary_path}")
        
        return trainer, models, results
    
    def run_model_evaluation(self, models, results, X_test, y_test, feature_names):
        """
        Step 5: Model Evaluation
        
        Args:
            models (dict): Dictionary of trained models
            results (dict): Dictionary of training results
            X_test: Test features
            y_test: Test target
            feature_names (list): List of feature names
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 5: MODEL EVALUATION")
        self.logger.info("="*70)
        
        evaluator = ModelEvaluator(self.config, self.logger)
        output_dir = self.config['output']['plots_dir']
        
        # Evaluate each model
        test_results = {}
        for model_name, model in models.items():
            self.logger.info(f"\nEvaluating {model_name} on test set...")
            metrics, predictions = evaluator.generate_evaluation_report(
                model, X_test, y_test, model_name, feature_names, './'
            )
            test_results[model_name] = {
                'test_metrics': metrics,
                'predictions': predictions
            }
        
        # Plot model comparison
        comparison_path = os.path.join(self.config['output']['plots_dir'], 'model_comparison.png')
        evaluator.plot_model_comparison(results, comparison_path)
        
        return test_results
    
    def run_prediction(self, best_model, preprocessor, feature_engineer, test_df):
        """
        Step 6: Make Predictions
        
        Args:
            best_model: Best trained model
            preprocessor: Fitted preprocessor
            feature_engineer: Feature engineer
            test_df: Test DataFrame
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("STEP 6: GENERATING PREDICTIONS")
        self.logger.info("="*70)
        
        predictor = ModelPredictor(self.config, self.logger)
        
        # Note: We're not using load_pipeline here since we already have the objects
        predictor.model = best_model
        predictor.preprocessor = preprocessor
        predictor.feature_engineer = feature_engineer
        
        # Make predictions
        predictions = predictor.predict(test_df)
        
        # Save predictions
        predictions_dir = self.config['output']['predictions_dir']
        os.makedirs(predictions_dir, exist_ok=True)
        
        output_df = test_df.copy()
        output_df['Predicted_Profit'] = predictions
        
        if 'Profit' in test_df.columns:
            output_df['Actual_Profit'] = test_df['Profit']
            output_df['Prediction_Error'] = output_df['Actual_Profit'] - output_df['Predicted_Profit']
            output_df['Absolute_Error'] = abs(output_df['Prediction_Error'])
        
        output_path = os.path.join(predictions_dir, f'predictions_{get_timestamp()}.csv')
        output_df.to_csv(output_path, index=False)
        
        self.logger.info(f"Predictions saved to: {output_path}")
    
    def run_complete_pipeline(self):
        """
        Run the complete end-to-end pipeline
        """
        try:
            # Step 1: Data Ingestion
            train_df, val_df, test_df = self.run_data_ingestion()
            
            # Step 2: Feature Engineering
            train_df_fe, val_df_fe, test_df_fe = self.run_feature_engineering(
                train_df, val_df, test_df
            )
            
            # Step 3: Preprocessing
            X_train, y_train, X_val, y_val, X_test, y_test, preprocessor = self.run_preprocessing(
                train_df_fe, val_df_fe, test_df_fe
            )
            
            feature_names = X_train.columns.tolist()
            
            # Step 4: Model Training
            trainer, models, results = self.run_model_training(
                X_train, y_train, X_val, y_val
            )
            
            # Step 5: Model Evaluation
            test_results = self.run_model_evaluation(
                models, results, X_test, y_test, feature_names
            )
            
            # Get best model
            best_model_name, best_model = trainer.get_best_model()
            
            # Step 6: Generate Predictions
            feature_engineer = FeatureEngineer(self.config, self.logger)
            self.run_prediction(best_model, preprocessor, feature_engineer, test_df)
            
            self.logger.info("\n" + "="*70)
            self.logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
            self.logger.info("="*70)
            self.logger.info(f"Best Model: {best_model_name}")
            self.logger.info(f"Models saved to: {self.config['output']['models_dir']}")
            self.logger.info(f"Plots saved to: {self.config['output']['plots_dir']}")
            self.logger.info(f"Reports saved to: {self.config['output']['reports_dir']}")
            self.logger.info(f"Predictions saved to: {self.config['output']['predictions_dir']}")
            self.logger.info("="*70)
            
        except Exception as e:
            self.logger.error(f"Pipeline failed with error: {str(e)}", exc_info=True)
            raise


def main():
    """
    Main function to run the pipeline
    """
    parser = argparse.ArgumentParser(description='E-commerce Profit Prediction Pipeline')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Run pipeline
    pipeline = MLPipeline(config_path=args.config)
    pipeline.run_complete_pipeline()


if __name__ == "__main__":
    main()
