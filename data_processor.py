import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import os

class DataProcessor:
    def __init__(self, csv_path='Dataset/Predict Hair Fall.csv'):
        self.csv_path = csv_path
        self.encoders = {}
        self.feature_columns = []
        self.target_columns = ['Hair Loss', 'Medications & Treatments', 'Hormonal Changes']
        
    def load_data(self):
        """Load the CSV data"""
        df = pd.read_csv(self.csv_path)
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data with label encoding"""
        df = df.copy()
        
        # Define feature columns (all except target columns)
        self.feature_columns = [col for col in df.columns if col not in self.target_columns]
        
        # Encode categorical features
        for col in self.feature_columns:
            if df[col].dtype == 'object':
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df[col] = self.encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[col] = self.encoders[col].transform(df[col].astype(str))
        
        # Encode target columns
        for col in self.target_columns:
            if col in df.columns and df[col].dtype == 'object':
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df[col] = self.encoders[col].fit_transform(df[col].astype(str))
        
        return df
    
    def get_xy(self, df, target_col):
        """Get X and y for a specific target column"""
        X = df[self.feature_columns]
        y = df[target_col]
        path='models/encoders.pkl'
        """Save label encoders"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.encoders, f)
        return X, y
    
    def save_encoders(self, path='models/encoders.pkl'):
        """Save label encoders"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.encoders, f)
    
    def load_encoders(self, path='models/encoders.pkl'):
        """Load label encoders"""
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.encoders = pickle.load(f)
            return True
        return False
    
    def encode_input(self, input_data):
        """Encode user input data"""
        encoded = {}
        for col, value in input_data.items():
            if col in self.encoders:
                try:
                    encoded[col] = self.encoders[col].transform([str(value)])[0]
                except:
                    encoded[col] = 0
            else:
                encoded[col] = value
        return encoded
    
    def decode_output(self, target_col, value):
        """Decode predicted value"""
        if target_col in self.encoders:
            try:
                return self.encoders[target_col].inverse_transform([value])[0]
            except:
                return value
        return value
    
    def get_feature_options(self):
        """Get all possible options for each feature"""
        options = {}
        for col, encoder in self.encoders.items():
            if col not in self.target_columns:
                options[col] = encoder.classes_.tolist()
        return options
