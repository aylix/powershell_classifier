#!/usr/bin/env python3
"""
Malicious Text Classifier
A lightweight machine learning classifier for detecting malicious patterns in text
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import logging
import os
import re
from datetime import datetime
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MaliciousTextClassifier:
    """Lightweight classifier using TF-IDF and traditional ML"""
    
    def __init__(self, model_dir='./model'):
        self.vectorizer = None
        self.model = None
        self.label_map = {'benign': 0, 'malicious': 1}
        self.reverse_label_map = {0: 'benign', 1: 'malicious'}
        self.model_type = None
        self.model_dir = model_dir
        
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        if not isinstance(text, str):
            text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\-\.\\/:]', ' ', text)
        
        # Replace multiple spaces with single space
        text = re.sub(r'\s+', ' ', text)
        
        # Strip whitespace
        text = text.strip()
        
        return text
    
    def load_data(self, csv_file_path):
        """Load and preprocess the labeled data"""
        logger.info(f"Loading data from {csv_file_path}")
        
        # Read the CSV file
        df = pd.read_csv(csv_file_path)
        
        # Check if required columns exist
        if 'text' not in df.columns or 'label' not in df.columns:
            raise ValueError("CSV must contain 'text' and 'label' columns")
        
        # Clean the data
        df = df.dropna(subset=['text', 'label'])
        df['text'] = df['text'].astype(str)
        
        # Preprocess text
        df['text_clean'] = df['text'].apply(self.preprocess_text)
        
        # Convert labels to numeric
        df['label_numeric'] = df['label'].map(self.label_map)
        
        # Remove any rows where label mapping failed
        df = df.dropna(subset=['label_numeric'])
        df['label_numeric'] = df['label_numeric'].astype(int)
        
        logger.info(f"Loaded {len(df)} samples")
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df

    def train_model(self, df, model_type='logistic_regression', test_size=0.2):
        """Train the classifier"""
        logger.info(f"Training {model_type} model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            df['text_clean'],
            df['label_numeric'],
            test_size=test_size,
            random_state=42,
            stratify=df['label_numeric']
        )
        
        logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),  # Include 1-3 grams
            stop_words='english',
            min_df=2,
            max_df=0.8
        )
        
        # Fit vectorizer and transform training data
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Choose and train model
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced'
            )
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        elif model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                random_state=42,
                class_weight='balanced',
                probability=True
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        self.model_type = model_type
        
        # Train the model
        self.model.fit(X_train_tfidf, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_tfidf)
        
        # Evaluate the model
        accuracy = accuracy_score(y_test, y_pred)
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['benign', 'malicious']))
        
        return accuracy

    def train(self, model_type='logistic_regression'):
        """Alias for train_model to match the expected interface"""
        if not hasattr(self, '_training_data'):
            raise ValueError("No training data loaded. Call load_data() first.")
        return self.train_model(self._training_data, model_type=model_type)

    def save_model(self, model_dir=None):
        """Save the trained model and vectorizer"""
        if model_dir:
            self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Save model and vectorizer
        joblib.dump(self.model, f'{self.model_dir}/model.pkl')
        joblib.dump(self.vectorizer, f'{self.model_dir}/vectorizer.pkl')
        
        # Save metadata
        metadata = {
            'model_type': self.model_type,
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(f'{self.model_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {self.model_dir}")
    
    def train_model(self, df, model_type='logistic_regression', test_size=0.2):
        """Train the classifier"""
        logger.info(f"Training {model_type} model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            df['text_clean'],
            df['label_numeric'],
            test_size=test_size,
            random_state=42,
            stratify=df['label_numeric']
        )
        
        logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
        
        # Create TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 3),  # Include 1-3 grams
            stop_words='english',
            min_df=2,
            max_df=0.8
        )
        
        # Fit vectorizer and transform training data
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Choose and train model
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced'
            )
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        elif model_type == 'svm':
            self.model = SVC(
                kernel='rbf',
                random_state=42,
                class_weight='balanced',
                probability=True
            )
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        
        self.model_type = model_type
        
        # Train the model
        self.model.fit(X_train_tfidf, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_tfidf)
        
        # Evaluate the model
        accuracy = accuracy_score(y_test, y_pred)
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['benign', 'malicious']))
        
        # Save the model
        self.save_model()
        
        return accuracy
    
    def save_model(self):
        """Save the trained model and vectorizer"""
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Save model and vectorizer
        joblib.dump(self.model, f'{self.model_dir}/model.pkl')
        joblib.dump(self.vectorizer, f'{self.model_dir}/vectorizer.pkl')
        
        # Save metadata
        metadata = {
            'model_type': self.model_type,
            'label_map': self.label_map,
            'reverse_label_map': self.reverse_label_map,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(f'{self.model_dir}/metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info(f"Model saved to {self.model_dir}")
    
    def load_model(self):
        """Load a previously trained model"""
        if not os.path.exists(self.model_dir):
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")
        
        logger.info(f"Loading model from {self.model_dir}")
        
        # Load model and vectorizer
        self.model = joblib.load(f'{self.model_dir}/model.pkl')
        self.vectorizer = joblib.load(f'{self.model_dir}/vectorizer.pkl')
        
        # Load metadata
        with open(f'{self.model_dir}/metadata.json', 'r') as f:
            metadata = json.load(f)
        
        self.model_type = metadata['model_type']
        self.label_map = metadata['label_map']
        
        # Fix the reverse_label_map to have integer keys
        reverse_map = metadata['reverse_label_map']
        self.reverse_label_map = {}
        for k, v in reverse_map.items():
            self.reverse_label_map[int(k)] = v
        
        logger.info(f"Loaded {self.model_type} model successfully!")
    
    def predict_text(self, text, return_probabilities=True):
        """Predict if a single text is malicious or benign"""
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please load a model first.")
        
        # Preprocess the text
        text_clean = self.preprocess_text(text)
        
        # Vectorize the text
        text_tfidf = self.vectorizer.transform([text_clean])
        
        # Make prediction
        prediction = self.model.predict(text_tfidf)[0]
        prediction_label = self.reverse_label_map[prediction]
        
        result = {
            'prediction': prediction_label,
            'text_preview': text[:100] + "..." if len(text) > 100 else text
        }
        
        if return_probabilities:
            probabilities = self.model.predict_proba(text_tfidf)[0]
            result['benign_probability'] = probabilities[0]
            result['malicious_probability'] = probabilities[1]
            result['confidence'] = max(probabilities)
        
        return result

