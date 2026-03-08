import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.metrics import precision_score, recall_score

from src_data_loader import DataLoader
from src_feature_engineering import ChurnFeatureEngineer
from src_model_training import ModelTrainer

st.set_page_config(page_title="Churn Prediction Dashboard", page_icon="📊", layout="wide")

@st.cache_resource
def load_and_prepare_data():
    loader = DataLoader("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
    df = loader.load_data()
    
    engineer = ChurnFeatureEngineer(df)
    df = engineer.engineer_all_features()
    
    X = df.drop(['Churn', 'customerID'], axis=1, errors='ignore')
    y = df['Churn']
    
    trainer = ModelTrainer()
    prep_data = trainer.preprocess_data(X, y)
    X_train = prep_data['X_train']
    X_test = prep_data['X_test']
    y_train = prep_data['y_train']
    y_test = prep_data['y_test']
    
    trainer.train_logistic_regression(X_train, y_train)
    trainer.train_random_forest(X_train, y_train)
    
    ensemble_proba = trainer.predict(X_test)
    
    return {'df': df, 'X_test': X_test, 'y_test': y_test, 'trainer': trainer, 'ensemble_proba': ensemble_proba}

st.sidebar.title("📊 Churn Prediction System")
page = st.sidebar.radio("Select Page:", ["🏠 Overview", "📈 Model Performance", "👥 Customer Segments"])

data = load_and_prepare_data()

if page == "🏠 Overview":
    st.title("Customer Churn Prediction System")
    st.markdown("### 🎯 Production-grade ML system for churn prediction")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        churn_rate = (data['y_test'] == 1).sum() / len(data['y_test'])
        st.metric("Churn Rate", f"{churn_rate:.1%}")
    
    with col2:
        y_pred = (data['ensemble_proba'] > 0.5).astype(int)
        precision = precision_score(data['y_test'], y_pred, zero_division=0)
        st.metric("Precision", f"{precision:.1%}")
    
    with col3:
        recall = recall_score(data['y_test'], y_pred, zero_division=0)
        st.metric("Recall", f"{recall:.1%}")
    
    with col4:
        roc_auc = roc_auc_score(data['y_test'], data['ensemble_proba'])
        st.metric("ROC-AUC", f"{roc_auc:.3f}")
    
    st.markdown("---")
    st.subheader("🔑 Top Features")
    importance = data['trainer'].get_feature_importance()
    
    if 'random_forest' in importance:
        top_features = importance['random_forest'].head(10)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(top_features['feature'], top_features['importance'], color='#667eea')
        ax.set_xlabel('Importance')
        ax.set_title('Top 10 Features Predicting Churn')
        ax.invert_yaxis()
        st.pyplot(fig)

elif page == "📈 Model Performance":
    st.title("Model Performance")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(data['y_test'], data['ensemble_proba'])
        roc_auc = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='#667eea', lw=2, label=f'AUC = {roc_auc:.3f}')
        ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
        ax.fill_between(fpr, tpr, alpha=0.2, color='#667eea')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Precision-Recall Curve")
        precision, recall, _ = precision_recall_curve(data['y_test'], data['ensemble_proba'])
        avg_precision = average_precision_score(data['y_test'], data['ensemble_proba'])
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, color='#764ba2', lw=2, label=f'AP = {avg_precision:.3f}')
        ax.fill_between(recall, precision, alpha=0.2, color='#764ba2')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.legend()
        ax.grid(alpha=0.3)
        st.pyplot(fig)

elif page == "👥 Customer Segments":
    st.title("Risk Segmentation")
    
    df_results = data['y_test'].reset_index(drop=True).to_frame()
    df_results['churn_prob'] = data['ensemble_proba']
    
    def assign_risk(prob):
        if prob >= 0.7: return "🔴 Critical"
        elif prob >= 0.5: return "🟡 High"
        elif prob >= 0.3: return "🟠 Medium"
        else: return "🟢 Low"
    
    df_results['risk'] = df_results['churn_prob'].apply(assign_risk)
    
    col1, col2, col3, col4 = st.columns(4)
    segments = df_results['risk'].value_counts()
    
    with col1:
        st.metric("🔴 Critical", segments.get("🔴 Critical", 0))
    with col2:
        st.metric("🟡 High", segments.get("🟡 High", 0))
    with col3:
        st.metric("🟠 Medium", segments.get("🟠 Medium", 0))
    with col4:
        st.metric("🟢 Low", segments.get("🟢 Low", 0))
    
    st.markdown("---")
    st.subheader("Recommended Actions")
    st.markdown("""
    **🔴 Critical Risk**: Phone call + $100-150 offer + Free upgrade
    
    **🟡 High Risk**: Email + $50-75 offer + Free support
    
    **🟠 Medium Risk**: Email campaign + $25-50 offer
    
    **🟢 Low Risk**: Regular engagement + Tips & updates
    """)
    
    st.markdown("---")
    fig, ax = plt.subplots(figsize=(10, 5))
    churn_by_risk = df_results.groupby('risk')['Churn'].apply(lambda x: (x == 'Yes').sum() / len(x))
    churn_by_risk.plot(kind='bar', ax=ax, color=['#e74c3c', '#f39c12', '#f1c40f', '#2ecc71'])
    ax.set_ylabel('Actual Churn Rate')
    ax.set_title('Churn Rate by Risk Segment')
    ax.set_ylim(0, 1)
    plt.xticks(rotation=45)
    st.pyplot(fig)

st.sidebar.markdown("---")
st.sidebar.info("**Churn Prediction System** - Production ML Pipeline")
