# deployment/monitoring/drift_detection.py

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import joblib
import json
from datetime import datetime, timedelta

class ModelMonitor:
    """
    Monitor model performance and data drift
    """
    
    def __init__(self, model_path='models/fraud_model.pkl'):
        self.model = joblib.load(model_path)
        self.reference_data = None
        self.drift_threshold = 0.05
        
    def load_reference_data(self, data_path):
        """Load reference data for drift detection"""
        self.reference_data = pd.read_csv(data_path)
        
    def detect_feature_drift(self, current_data):
        """
        Detect drift using Kolmogorov-Smirnov test
        """
        drift_results = {}
        drifted_features = []
        
        for col in self.reference_data.columns:
            if col in current_data.columns:
                # KS test
                ks_stat, p_value = ks_2samp(
                    self.reference_data[col].dropna(),
                    current_data[col].dropna()
                )
                
                is_drifted = p_value < self.drift_threshold
                drift_results[col] = {
                    'ks_statistic': ks_stat,
                    'p_value': p_value,
                    'drifted': is_drifted
                }
                
                if is_drifted:
                    drifted_features.append(col)
        
        # Summary
        summary = {
            'total_features': len(drift_results),
            'drifted_features': len(drifted_features),
            'drift_rate': len(drifted_features) / len(drift_results),
            'drifted_features_list': drifted_features,
            'timestamp': datetime.now().isoformat()
        }
        
        return summary, drift_results
    
    def calculate_performance_metrics(self, X, y_true):
        """Calculate current performance"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        y_pred = self.model.predict(X)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'timestamp': datetime.now().isoformat()
        }
        
        return metrics
    
    def check_performance_degradation(self, current_metrics, baseline_metrics, threshold=0.1):
        """Check if performance has degraded significantly"""
        degradation = {}
        
        for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
            if metric in current_metrics and metric in baseline_metrics:
                diff = current_metrics[metric] - baseline_metrics[metric]
                degradation[metric] = {
                    'diff': diff,
                    'degraded': abs(diff) > threshold
                }
        
        return degradation
    
    def generate_report(self):
        """Generate monitoring report"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'model_version': '1.0.0',
            'status': 'monitoring'
        }
        
        return report

# Usage
monitor = ModelMonitor()
monitor.load_reference_data('data/processed/reference_data.csv')

# Check drift on new data
new_data = pd.read_csv('data/processed/new_transactions.csv')
drift_summary, drift_details = monitor.detect_feature_drift(new_data)

print(f"Drift detected in {drift_summary['drift_rate']:.1%} of features")
if drift_summary['drifted_features']:
    print(f"Drifted features: {drift_summary['drifted_features_list']}")