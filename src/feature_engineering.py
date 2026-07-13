# src/feature_engineering.py

import pandas as pd
import numpy as np
from datetime import datetime
from scipy import stats

class FraudFeatureEngineer:
    """
    Advanced feature engineering for fraud detection
    """
    
    def __init__(self, df):
        self.df = df.copy()
        
    def create_aggregated_features(self):
        """Create statistical features per user (if user ID available)"""
        # If we had user IDs, we'd do:
        # user_stats = self.df.groupby('user_id').agg({
        #     'Amount': ['mean', 'std', 'max', 'min', 'count'],
        #     'Time': ['mean', 'std']
        # })
        # return user_stats
        pass
    
    def create_time_features(self):
        """Extract time-based features"""
        if 'Time' in self.df.columns:
            # Convert seconds to hours (assuming Time is in seconds)
            self.df['Hour'] = (self.df['Time'] / 3600) % 24
            self.df['DayOfWeek'] = (self.df['Time'] / (3600*24)) % 7
            self.df['Weekend'] = ((self.df['DayOfWeek'] >= 5) & 
                                  (self.df['DayOfWeek'] <= 6)).astype(int)
        return self
    
    def create_transaction_features(self):
        """Create transaction-based features"""
        # Fraud often happens at unusual amounts
        self.df['Amount_Rounded'] = np.round(self.df['Amount'] / 10) * 10
        self.df['Amount_Log'] = np.log1p(self.df['Amount'])
        
        # Is amount a round number? (fraudsters often use round amounts)
        self.df['Is_Round_Amount'] = ((self.df['Amount'] % 10) == 0).astype(int)
        
        # Amount relative to median
        self.df['Amount_ZScore'] = stats.zscore(self.df['Amount'])
        
        return self
    
    def create_interaction_features(self):
        """Create interaction between PCA components"""
        # Fraud often involves specific combinations
        for i in range(1, 29):
            for j in range(i+1, 29):
                if j <= 10:  # Limit to first 10 to avoid explosion
                    col_name = f'V{i}_V{j}_interaction'
                    self.df[col_name] = self.df[f'V{i}'] * self.df[f'V{j}']
        return self
    
    def create_anomaly_features(self):
        """Isolation Forest scores as features"""
        from sklearn.ensemble import IsolationForest
        
        # Use only PCA components for anomaly detection
        pca_features = [f'V{i}' for i in range(1, 29)]
        
        iso_forest = IsolationForest(contamination=0.01, random_state=42)
        self.df['Anomaly_Score'] = iso_forest.fit_predict(self.df[pca_features])
        self.df['Anomaly_Score'] = np.where(self.df['Anomaly_Score'] == -1, 1, 0)
        
        return self
    
    def create_special_features(self):
        """Domain-specific features"""
        # Fraud often happens in quick succession
        # Sort by time and create rolling features
        if 'Time' in self.df.columns:
            self.df = self.df.sort_values('Time')
            
            # Previous transaction amount for same "user"
            self.df['Prev_Amount'] = self.df['Amount'].shift(1)
            self.df['Amount_Change'] = self.df['Amount'] - self.df['Prev_Amount']
            
            # Rolling average of last 5 transactions
            self.df['Rolling_Avg_5'] = self.df['Amount'].rolling(5).mean()
            self.df['Rolling_Std_5'] = self.df['Amount'].rolling(5).std()
            
        return self
    
    def get_features(self):
        """Return engineered features"""
        return self.df

# Usage
engineer = FraudFeatureEngineer(df)
df_engineered = (engineer
                 .create_time_features()
                 .create_transaction_features()
                 .create_special_features()
                 .get_features())

print(f"Original features: {df.shape[1]}")
print(f"Engineered features: {df_engineered.shape[1]}")