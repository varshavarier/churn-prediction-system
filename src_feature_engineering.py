import pandas as pd
import numpy as np
import logging
from typing import List

logger = logging.getLogger(__name__)

class ChurnFeatureEngineer:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.numeric_features = []
    
    def create_tenure_risk_features(self) -> pd.DataFrame:
        df = self.df.copy()
        df['tenure_group'] = pd.cut(df['tenure'], 
                                     bins=[0, 12, 24, 36, 100],
                                     labels=['0-12_months', '1-2_years', 
                                            '2-3_years', '3+_years'],
                                     include_lowest=True)
        df['is_early_stage'] = (df['tenure'] <= 12).astype(int)
        df['tenure_log'] = np.log1p(df['tenure'])
        df['tenure_squared'] = df['tenure'] ** 2
        
        logger.info("Created tenure risk features")
        self.numeric_features.extend(['tenure_log', 'tenure_squared'])
        return df
    
    def create_service_engagement_features(self) -> pd.DataFrame:
        df = self.df.copy()
        df['num_services'] = (
            (df['PhoneService'] == 'Yes').astype(int) +
            (df['OnlineSecurity'] == 'Yes').astype(int) +
            (df['OnlineBackup'] == 'Yes').astype(int) +
            (df['DeviceProtection'] == 'Yes').astype(int) +
            (df['TechSupport'] == 'Yes').astype(int) +
            (df['StreamingTV'] == 'Yes').astype(int) +
            (df['StreamingMovies'] == 'Yes').astype(int)
        )
        
        df['commitment_services'] = (
            (df['OnlineSecurity'] == 'Yes').astype(int) +
            (df['TechSupport'] == 'Yes').astype(int) +
            (df['DeviceProtection'] == 'Yes').astype(int) * 0.5
        )
        
        df['entertainment_services'] = (
            (df['StreamingTV'] == 'Yes').astype(int) +
            (df['StreamingMovies'] == 'Yes').astype(int)
        )
        
        df['has_essential_combo'] = (
            ((df['PhoneService'] == 'Yes') & 
             (df['OnlineSecurity'] != 'No') & 
             (df['TechSupport'] == 'Yes')).astype(int)
        )
        
        df['service_adoption_rate'] = df['num_services'] / (df['tenure'] / 12 + 1)
        
        logger.info("Created service engagement features")
        self.numeric_features.extend([
            'num_services', 'commitment_services', 'entertainment_services',
            'has_essential_combo', 'service_adoption_rate'
        ])
        return df
    
    def create_price_sensitivity_features(self) -> pd.DataFrame:
        df = self.df.copy()
        df['monthly_charge_normalized'] = (
            (df['MonthlyCharges'] - df['MonthlyCharges'].mean()) / 
            df['MonthlyCharges'].std()
        )
        
        df['num_services_temp'] = (
            (df['PhoneService'] == 'Yes').astype(int) +
            (df['OnlineSecurity'] == 'Yes').astype(int) +
            (df['OnlineBackup'] == 'Yes').astype(int) +
            (df['DeviceProtection'] == 'Yes').astype(int) +
            (df['TechSupport'] == 'Yes').astype(int) +
            (df['StreamingTV'] == 'Yes').astype(int) +
            (df['StreamingMovies'] == 'Yes').astype(int)
        )
        df['price_per_service'] = df['MonthlyCharges'] / (df['num_services_temp'] + 1)
        df.drop('num_services_temp', axis=1, inplace=True)
        
        df['charge_to_tenure_ratio'] = df['MonthlyCharges'] / (df['tenure'] + 1)
        
        charge_p75 = df['MonthlyCharges'].quantile(0.75)
        df['is_high_charge'] = (df['MonthlyCharges'] > charge_p75).astype(int)
        
        df['high_charge_month_to_month'] = (
            ((df['Contract'] == 'Month-to-month').astype(int) *
             df['is_high_charge'])
        )
        
        logger.info("Created price sensitivity features")
        self.numeric_features.extend([
            'monthly_charge_normalized', 'price_per_service',
            'charge_to_tenure_ratio', 'is_high_charge', 'high_charge_month_to_month'
        ])
        return df
    
    def create_internet_quality_features(self) -> pd.DataFrame:
        df = self.df.copy()
        service_risk = {
            'Fiber optic': 0.75,
            'DSL': 0.25,
            'No': 0.0
        }
        df['internet_service_risk'] = df['InternetService'].map(service_risk)
        
        df['has_internet_support'] = (
            ((df['InternetService'] != 'No') & 
             (df['TechSupport'] == 'Yes')).astype(int)
        )
        
        df['internet_with_entertainment'] = (
            ((df['InternetService'] != 'No') & 
             ((df['StreamingTV'] == 'Yes') | (df['StreamingMovies'] == 'Yes'))).astype(int)
        )
        
        logger.info("Created internet quality features")
        self.numeric_features.extend([
            'internet_service_risk', 'has_internet_support', 'internet_with_entertainment'
        ])
        return df
    
    def create_payment_stability_features(self) -> pd.DataFrame:
        df = self.df.copy()
        payment_stability = {
            'Electronic check': 0.3,
            'Mailed check': 0.5,
            'Bank transfer (automatic)': 0.9,
            'Credit card (automatic)': 0.85
        }
        df['payment_stability_score'] = df['PaymentMethod'].map(payment_stability)
        
        df['is_paperless'] = (df['PaperlessBilling'] == 'Yes').astype(int)
        
        df['is_autopay'] = (
            df['PaymentMethod'].isin(['Bank transfer (automatic)', 'Credit card (automatic)'])
        ).astype(int)
        
        logger.info("Created payment stability features")
        self.numeric_features.extend([
            'payment_stability_score', 'is_paperless', 'is_autopay'
        ])
        return df
    
    def create_commitment_score(self) -> pd.DataFrame:
        df = self.df.copy()
        
        commitment_factors = {
            'tenure': (df['tenure'] / df['tenure'].max()),
            'services': (df['num_services'] / df['num_services'].max()) if 'num_services' in df else 0,
            'payment_stability': df['payment_stability_score'] if 'payment_stability_score' in df else 0,
            'support': ((df['TechSupport'] == 'Yes').astype(float)),
            'contract_lock': 1.0 - (df['Contract'] == 'Month-to-month').astype(float),
        }
        
        weights = {
            'tenure': 0.2,
            'services': 0.3,
            'payment_stability': 0.2,
            'support': 0.15,
            'contract_lock': 0.15,
        }
        
        df['commitment_score'] = sum(
            commitment_factors[k] * weights[k] for k in commitment_factors.keys()
        )
        
        df['churn_risk_score'] = 1.0 - df['commitment_score']
        
        logger.info("Created commitment score features")
        self.numeric_features.extend(['commitment_score', 'churn_risk_score'])
        return df
    
    def engineer_all_features(self) -> pd.DataFrame:
        logger.info("Starting advanced feature engineering...")
        
        df = self.df.copy()
        df = self.create_tenure_risk_features()
        df = self.create_service_engagement_features()
        df = self.create_price_sensitivity_features()
        df = self.create_internet_quality_features()
        df = self.create_payment_stability_features()
        df = self.create_commitment_score()
        
        logger.info(f"Feature engineering complete!")
        logger.info(f"Created {len(self.numeric_features)} numeric features")
        logger.info(f"Total features now: {len(df.columns)}")
        
        return df
    
    def get_engineered_features(self) -> List[str]:
        return self.numeric_features


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src_data_loader import DataLoader
    
    loader = DataLoader("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
    df = loader.load_data()
    
    engineer = ChurnFeatureEngineer(df)
    df = engineer.engineer_all_features()
    
    print("\n=== Feature Engineering Results ===")
    print(f"Original features: 21")
    print(f"Engineered features: {len(engineer.numeric_features)}")
    print(f"\nNew features created:")
    for feat in engineer.numeric_features:
        print(f"  • {feat}")
