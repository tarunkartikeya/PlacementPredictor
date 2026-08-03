import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder

class PlacementPreprocessor:
    def __init__(self):
        self.means = {}
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        self.numeric_cols = [
            'CGPA', 'AttendancePercent', 'Internships', 'Projects', 
            'Workshops', 'Certifications', 'Publications', 'ExtraCurricular',
            'AptitudeTestScore', 'SoftSkillsRating', 'CodingTestScore', 'MockInterviewScore'
        ]
        self.cols_to_impute = ['Workshops', 'AptitudeTestScore', 'SoftSkillsRating', 'CodingTestScore', 'MockInterviewScore']
        self.cols_to_scale = ['AptitudeTestScore', 'SoftSkillsRating', 'CodingTestScore', 'MockInterviewScore']
        self.categorical_cols = ['Gender', 'CollegeTier', 'Stream', 'HistoryOfBacklogs', 'Hostel', 'CGPA_Tier']
        self.feature_names = []

    def fit(self, df):
        # 1. Compute means for imputation on training set
        for col in self.cols_to_impute:
            if col in df.columns:
                self.means[col] = df[col].mean()
            else:
                self.means[col] = 0.0

        # Fill missing values to fit scaler/encoder
        df_imputed = df.copy()
        for col, mean_val in self.means.items():
            df_imputed[col] = df_imputed[col].fillna(mean_val)

        # 2. Fit scaler
        self.scaler.fit(df_imputed[self.cols_to_scale])

        # 3. Fit encoder
        self.encoder.fit(df_imputed[self.categorical_cols])

        # Save feature names order for tracking
        encoded_cat_names = list(self.encoder.get_feature_names_out(self.categorical_cols))
        unscaled_numeric = [col for col in self.numeric_cols if col not in self.cols_to_scale]
        
        self.feature_names = unscaled_numeric + [f"Standardized_{col}" for col in self.cols_to_scale] + encoded_cat_names

    def transform(self, df):
        df_transformed = df.copy()
        
        # 1. Impute
        for col, mean_val in self.means.items():
            if col in df_transformed.columns:
                df_transformed[col] = df_transformed[col].fillna(mean_val)
            else:
                df_transformed[col] = mean_val

        # 2. Scale
        scaled_features = self.scaler.transform(df_transformed[self.cols_to_scale])
        for i, col in enumerate(self.cols_to_scale):
            df_transformed[f"Standardized_{col}"] = scaled_features[:, i]

        # 3. Encode categorical
        encoded_cat = self.encoder.transform(df_transformed[self.categorical_cols])
        encoded_cat_names = self.encoder.get_feature_names_out(self.categorical_cols)
        encoded_df = pd.DataFrame(encoded_cat, columns=encoded_cat_names, index=df_transformed.index)

        # Combine
        unscaled_numeric = [col for col in self.numeric_cols if col not in self.cols_to_scale]
        scaled_numeric_names = [f"Standardized_{col}" for col in self.cols_to_scale]
        
        X_numeric = df_transformed[unscaled_numeric + scaled_numeric_names]
        X = pd.concat([X_numeric, encoded_df], axis=1)
        
        # Ensure correct column order
        X = X[self.feature_names]
        return X
