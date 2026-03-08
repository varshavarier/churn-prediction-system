import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Optional
import pickle

logger = logging.getLogger(__name__)

class DataLoader:
    """Handles all data loading operations."""
    
    def __init__(self, data_path: str, cache_dir: str = "data/processed/"):
        """
        Initialize data loader.
        
        Args:
            data_path: URL or local path to CSV
            cache_dir: Directory to cache processed data
        """
        self.data_path = data_path
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.df = None
        
    def load_data(self, use_cache: bool = True) -> pd.DataFrame:
        """
        Load data from source or cache.
        
        Args:
            use_cache: Whether to use cached data if available
            
        Returns:
            Loaded dataframe
        """
        cache_file = self.cache_dir / "data_raw.pkl"
        
        if use_cache and cache_file.exists():
            logger.info("Loading data from cache...")
            with open(cache_file, 'rb') as f:
                self.df = pickle.load(f)
            return self.df
        
        logger.info(f"Loading data from {self.data_path}...")
        try:
            self.df = pd.read_csv(self.data_path)
            logger.info(f"Data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
            
            with open(cache_file, 'wb') as f:
                pickle.dump(self.df, f)
            logger.info("Data cached for future use")
            
            return self.df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def validate_data(self) -> dict:
        """
        Validate data quality and return report.
        
        Returns:
            Dictionary with validation report
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        report = {
            'total_rows': len(self.df),
            'total_columns': len(self.df.columns),
            'missing_values': self.df.isnull().sum().sum(),
            'missing_by_column': self.df.isnull().sum().to_dict(),
            'duplicates': self.df.duplicated().sum(),
            'dtypes': self.df.dtypes.to_dict(),
        }
        
        logger.info(f"Validation Report: {report['total_rows']} rows, "
                   f"{report['missing_values']} missing values, "
                   f"{report['duplicates']} duplicates")
        
        return report
    
    def analyze_target(self, target_col: str = 'Churn') -> dict:
        """
        Analyze target variable distribution.
        
        Args:
            target_col: Name of target column
            
        Returns:
            Dictionary with churn statistics
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        if target_col not in self.df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        if self.df[target_col].dtype == 'object':
            churn_counts = self.df[target_col].value_counts()
            churn_rate = (self.df[target_col] == 'Yes').sum() / len(self.df)
        else:
            churn_counts = self.df[target_col].value_counts()
            churn_rate = self.df[target_col].mean()
        
        report = {
            'churn_distribution': churn_counts.to_dict(),
            'churn_rate': churn_rate,
            'retained_count': churn_counts.get('No', (1 - churn_rate) * len(self.df)),
            'churned_count': churn_counts.get('Yes', churn_rate * len(self.df)),
            'class_imbalance_ratio': churn_rate / (1 - churn_rate),
        }
        
        logger.info(f"Target Analysis: {report['churn_rate']:.1%} churn rate, "
                   f"Class imbalance ratio: {report['class_imbalance_ratio']:.2f}:1")
        
        return report


def get_feature_groups(df: pd.DataFrame) -> dict:
    """
    Automatically categorize features.
    
    Args:
        df: Input dataframe
        
    Returns:
        Dictionary mapping feature types to column names
    """
    feature_groups = {
        'numeric': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical': df.select_dtypes(include=['object']).columns.tolist(),
    }
    
    if 'Churn' in feature_groups['categorical']:
        feature_groups['categorical'].remove('Churn')
    if 'customerID' in feature_groups['categorical']:
        feature_groups['categorical'].remove('customerID')
    
    return feature_groups


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    loader = DataLoader(
        data_path="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    )
    
    df = loader.load_data()
    print("\n=== Data Validation ===")
    validation = loader.validate_data()
    print(f"Rows: {validation['total_rows']}, Columns: {validation['total_columns']}")
    print(f"Missing values: {validation['missing_values']}")
    
    print("\n=== Target Analysis ===")
    target_info = loader.analyze_target()
    print(f"Churn rate: {target_info['churn_rate']:.1%}")
    print(f"Class imbalance: {target_info['class_imbalance_ratio']:.2f}:1")
    
    print("\n=== Feature Groups ===")
    groups = get_feature_groups(df)
    print(f"Numeric features: {len(groups['numeric'])}")
    print(f"Categorical features: {len(groups['categorical'])}")
    
    print("\nFirst few rows:")
    print(df.head())
