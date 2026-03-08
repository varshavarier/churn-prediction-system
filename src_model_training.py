import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
import pickle

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_names = None
    
    def preprocess_data(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
        logger.info("Preprocessing data...")
        
        if y.dtype == 'object':
            y_binary = (y == 'Yes').astype(int)
        else:
            y_binary = y.astype(int)
        
        categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        X_processed = X.copy()
        
        for col in categorical_cols:
            if col in X_processed.columns and X_processed[col].dtype == 'object':
                le = LabelEncoder()
                X_processed[col] = le.fit_transform(X_processed[col])
                self.label_encoders[col] = le
        
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y_binary, test_size=test_size, random_state=self.random_state, stratify=y_binary
        )
        
        scaler = StandardScaler()
        numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
        
        self.scalers['numeric'] = scaler
        self.feature_names = X_train.columns.tolist()
        
        logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")
        
        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': self.feature_names,
        }
    
    def train_logistic_regression(self, X_train: pd.DataFrame, y_train: pd.Series, class_weight: str = 'balanced'):
        logger.info("Training Logistic Regression...")
        model = LogisticRegression(max_iter=1000, random_state=self.random_state, class_weight=class_weight, solver='lbfgs')
        model.fit(X_train, y_train)
        self.models['logistic_regression'] = model
        logger.info("Logistic Regression trained")
        return model
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series, class_weight: str = 'balanced_subsample', n_estimators: int = 100, max_depth: int = 10):
        logger.info("Training Random Forest...")
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=self.random_state, class_weight=class_weight, n_jobs=-1, min_samples_split=10, min_samples_leaf=5)
        model.fit(X_train, y_train)
        self.models['random_forest'] = model
        logger.info("Random Forest trained")
        return model
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series, scale_pos_weight: float = 3.0, n_estimators: int = 100, max_depth: int = 6):
        if not XGBOOST_AVAILABLE:
            logger.warning("XGBoost not available. Skipping.")
            return None
        
        logger.info("Training XGBoost...")
        model = XGBClassifier(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1, random_state=self.random_state, scale_pos_weight=scale_pos_weight, subsample=0.8, colsample_bytree=0.8, use_label_encoder=False, eval_metric='logloss', verbosity=0)
        model.fit(X_train, y_train)
        self.models['xgboost'] = model
        logger.info("XGBoost trained")
        return model
    
    def evaluate_model(self, model, model_name: str, X_test: pd.DataFrame, y_test: pd.Series):
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'model': model_name,
            'accuracy': (y_pred == y_test).mean(),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
        }
        
        logger.info(f"\n{model_name} Performance:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.3f}")
        logger.info(f"  Precision: {metrics['precision']:.3f}")
        logger.info(f"  Recall:    {metrics['recall']:.3f}")
        logger.info(f"  F1 Score:  {metrics['f1']:.3f}")
        logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.3f}")
        
        return metrics
    
    def evaluate_all_models(self, X_test: pd.DataFrame, y_test: pd.Series):
        logger.info("\n" + "="*60)
        logger.info("FINAL MODEL COMPARISON")
        logger.info("="*60)
        
        results = []
        for model_name, model in self.models.items():
            metrics = self.evaluate_model(model, model_name, X_test, y_test)
            results.append(metrics)
        
        df_results = pd.DataFrame(results)
        print("\nModel Performance Summary:")
        print(df_results[[col for col in df_results.columns if col not in ['y_pred', 'y_pred_proba']]].to_string(index=False))
        
        return df_results
    
    def predict(self, X_test: pd.DataFrame, weights=None):
        if len(self.models) == 0:
            raise ValueError("No trained models available")
        
        if weights is None:
            weights = {name: 1.0 / len(self.models) for name in self.models.keys()}
        
        ensemble_proba = np.zeros(len(X_test))
        for model_name, model in self.models.items():
            weight = weights.get(model_name, 0)
            proba = model.predict_proba(X_test)[:, 1]
            ensemble_proba += weight * proba
        
        return ensemble_proba
    
    def get_feature_importance(self):
        importance_dict = {}
        
        if 'logistic_regression' in self.models:
            lr_model = self.models['logistic_regression']
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': np.abs(lr_model.coef_[0])
            }).sort_values('importance', ascending=False)
            importance_dict['logistic_regression'] = importance
        
        if 'random_forest' in self.models:
            rf_model = self.models['random_forest']
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False)
            importance_dict['random_forest'] = importance
        
        if 'xgboost' in self.models:
            xgb_model = self.models['xgboost']
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': xgb_model.feature_importances_
            }).sort_values('importance', ascending=False)
            importance_dict['xgboost'] = importance
        
        return importance_dict
    
    def save_models(self, directory: str = 'models/'):
        import os
        os.makedirs(directory, exist_ok=True)
        for model_name, model in self.models.items():
            filepath = os.path.join(directory, f'{model_name}.pkl')
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            logger.info(f"Saved {model_name}")
    
    def load_models(self, directory: str = 'models/'):
        import os
        for filename in os.listdir(directory):
            if filename.endswith('.pkl'):
                model_name = filename.replace('.pkl', '')
                filepath = os.path.join(directory, filename)
                with open(filepath, 'rb') as f:
                    self.models[model_name] = pickle.load(f)
                logger.info(f"Loaded {model_name}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src_data_loader import DataLoader
    from src_feature_engineering import ChurnFeatureEngineer
    
    loader = DataLoader("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
    df = loader.load_data()
    
    engineer = ChurnFeatureEngineer(df)
    df = engineer.engineer_all_features()
    
    X = df.drop(['Churn', 'customerID'], axis=1, errors='ignore')
    y = df['Churn']
    
    trainer = ModelTrainer()
    prep_data = trainer.preprocess_data(X, y)
    X_train, X_test = prep_data['X_train'], prep_data['X_test']
    y_train, y_test = prep_data['y_train'], prep_data['y_test']
    
    trainer.train_logistic_regression(X_train, y_train)
    trainer.train_random_forest(X_train, y_train)
    trainer.train_xgboost(X_train, y_train)
    
    results = trainer.evaluate_all_models(X_test, y_test)
