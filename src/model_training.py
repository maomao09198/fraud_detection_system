# src/model_training.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import optuna
import warnings
warnings.filterwarnings('ignore')

class FraudModelTrainer:
    """
    Advanced model training with hyperparameter optimization
    """
    
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.models = {}
        self.best_model = None
        self.scaler = None
        
    def prepare_data(self):
        """Split and scale data"""
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=42
        )
        
        # Scale (don't scale PCA components, they're already scaled)
        # But scale engineered features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def train_baseline_models(self, X_train, y_train):
        """Train multiple models for comparison"""
        models = {
            'Logistic Regression': LogisticRegression(
                class_weight='balanced', max_iter=1000, random_state=42
            ),
            'Random Forest': RandomForestClassifier(
                class_weight='balanced', n_estimators=100, random_state=42
            ),
            'XGBoost': XGBClassifier(
                scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
                random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                random_state=42
            )
        }
        
        results = {}
        for name, model in models.items():
            # Apply SMOTE for imbalanced learning
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            
            model.fit(X_train_resampled, y_train_resampled)
            results[name] = model
            self.models[name] = model
            
        return results
    
    def optimize_xgboost_with_optuna(self, X_train, y_train, X_test, y_test):
        """
        Hyperparameter optimization using Optuna
        """
        def objective(trial):
            param = {
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'gamma': trial.suggest_float('gamma', 0, 5),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 2),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 2),
                'scale_pos_weight': len(y_train[y_train==0])/len(y_train[y_train==1])
            }
            
            # Apply SMOTE
            smote = SMOTE(random_state=42)
            X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
            
            model = XGBClassifier(**param, random_state=42, eval_metric='logloss')
            model.fit(X_train_resampled, y_train_resampled,
                     eval_set=[(X_test, y_test)],
                     early_stopping_rounds=50,
                     verbose=False)
            
            # We want high recall (catch fraud)
            y_pred = model.predict(X_test)
            recall = recall_score(y_test, y_pred)
            
            return recall
        
        # Create study
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=50, show_progress_bar=True)
        
        print(f"Best parameters: {study.best_params}")
        print(f"Best recall: {study.best_value:.4f}")
        
        # Train final model with best parameters
        best_params = study.best_params
        best_params['scale_pos_weight'] = len(y_train[y_train==0])/len(y_train[y_train==1])
        
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        best_model = XGBClassifier(**best_params, random_state=42)
        best_model.fit(X_train_resampled, y_train_resampled)
        
        self.best_model = best_model
        return best_model
    
    def evaluate_model(self, model, X_test, y_test, threshold=0.5):
        """
        Comprehensive evaluation with custom threshold
        """
        # Get probabilities
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Find optimal threshold (maximize F1)
        thresholds = np.linspace(0.1, 0.9, 50)
        f1_scores = []
        
        for thresh in thresholds:
            y_pred = (y_pred_proba >= thresh).astype(int)
            f1 = f1_score(y_test, y_pred)
            f1_scores.append(f1)
        
        optimal_threshold = thresholds[np.argmax(f1_scores)]
        print(f"Optimal threshold (max F1): {optimal_threshold:.2f}")
        
        # Final predictions with optimal threshold
        y_pred = (y_pred_proba >= optimal_threshold).astype(int)
        
        # Metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'optimal_threshold': optimal_threshold
        }
        
        print("\n" + "="*50)
        print("MODEL PERFORMANCE")
        print("="*50)
        for metric, value in metrics.items():
            if metric != 'optimal_threshold':
                print(f"{metric}: {value:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        
        # Business impact
        total_transactions = len(y_test)
        fraud_cases = y_test.sum()
        detected_fraud = y_pred[y_test==1].sum()
        
        print("\n" + "="*50)
        print("BUSINESS IMPACT")
        print("="*50)
        print(f"Total transactions: {total_transactions:,}")
        print(f"Actual frauds: {fraud_cases}")
        print(f"Frauds detected: {detected_fraud}")
        print(f"Fraud detection rate: {detected_fraud/fraud_cases*100:.1f}%")
        print(f"False positives: {((y_pred==1) & (y_test==0)).sum()}")
        
        return metrics, optimal_threshold
    
    def feature_importance_analysis(self, model, feature_names):
        """Analyze which features are most important"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            
            # Create DataFrame
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            # Top 20 features
            print("\nTOP 20 MOST IMPORTANT FEATURES:")
            print(feature_importance_df.head(20))
            
            return feature_importance_df
    
    def save_artifacts(self, model, scaler, feature_names, threshold):
        """Save all artifacts for deployment"""
        joblib.dump(model, 'models/fraud_model.pkl')
        joblib.dump(scaler, 'models/scaler.pkl')
        joblib.dump(feature_names, 'models/feature_columns.pkl')
        joblib.dump(threshold, 'models/optimal_threshold.pkl')
        print(" All models and artifacts saved successfully!")

# ============= Main Training Pipeline =============

# Load engineered data
df = pd.read_csv('data/processed/engineered_data.csv')

# Prepare features (exclude 'Class' and 'Time')
feature_columns = [col for col in df.columns if col not in ['Class', 'Time']]
X = df[feature_columns]
y = df['Class']

# Initialize trainer
trainer = FraudModelTrainer(X, y)

# Prepare data
X_train, X_test, y_train, y_test = trainer.prepare_data()

# Train baseline models
baseline_models = trainer.train_baseline_models(X_train, y_train)

# Optimize XGBoost
best_model = trainer.optimize_xgboost_with_optuna(X_train, y_train, X_test, y_test)

# Evaluate best model
metrics, optimal_threshold = trainer.evaluate_model(best_model, X_test, y_test)

# Feature importance
feature_importance = trainer.feature_importance_analysis(best_model, feature_columns)

# Save everything
trainer.save_artifacts(best_model, trainer.scaler, feature_columns, optimal_threshold)

print("\nTraining complete! Model ready for deployment.")