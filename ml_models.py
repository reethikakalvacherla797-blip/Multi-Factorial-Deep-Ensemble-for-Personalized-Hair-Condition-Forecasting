import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import os
import json
from src import SRC

from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import LabelEncoder



class MLClassifiers:
    def __init__(self):
        self.classifiers = {
            'SVM': SVC(kernel='rbf', random_state=42, probability=True),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(max_depth=2, min_samples_split=50, random_state=42),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42)
        }
        self.results = {}
        
    def train_classifiers(self, X_train, X_test, y_train, y_test, target_name):
        """Train all classifiers and return results"""
        results = {}
        
        for name, clf in self.classifiers.items():
            # Train model
            clf.fit(X_train, y_train)
            
            # Predict
            y_pred = clf.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            cm = confusion_matrix(y_test, y_pred)
            #cr = classification_report(y_test, y_pred, zero_division=0)
            
            encoders = {}
            encoders_path = "models/encoders.pkl"

            if os.path.exists(encoders_path):
                encoders = joblib.load(encoders_path)
                print("✅ Loaded encoders:", list(encoders.keys()))
            else:
                print("⚠️ Encoder file not found, proceeding without decoding.")

            # Generate classification reports for each target
            print(f"\n📊 Classification Report for Target: {target_name}")

            le = encoders.get(target_name, None)

            if le is not None:
                target_labels = le.classes_
                cr = classification_report(y_test, y_pred,target_names=target_labels, zero_division=0)
            else:
                cr = classification_report(y_test, y_pred, zero_division=0)
                
            results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'confusion_matrix': cm.tolist(),
                'classification_report': cr,
                'model': clf
            }
        
        return results
    
    def save_models(self, results, target_name):
        """Save trained models"""
        os.makedirs('models', exist_ok=True)
        for name, result in results.items():
            model_path = f'models/{target_name}_{name.replace(" ", "_")}.pkl'
            joblib.dump(result['model'], model_path)
    
    def load_models(self, target_name):
        """Load trained models"""
        results = {}
        for name in self.classifiers.keys():
            model_path = f'models/{target_name}_{name.replace(" ", "_")}.pkl'
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                results[name] = {'model': model}
        return results if results else None


class ProbabilisticEnsembleDL:
    """Probabilistic Neural Network (PNN) with SRC Classifier"""

    def __init__(self, input_dim, num_classes,target_column):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.dnn_model = None
        self.SRC_model = SRC()
        self.final_model = None
        self.target_column =target_column

    def build_pnn(self):
        """Build Probabilistic Neural Network"""
        model = Sequential()
        model.add(layers.Dense(128, activation='relu', input_shape=(self.input_dim,)))
        model.add(layers.BatchNormalization())
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dense(32, activation='relu'))
        model.add(layers.BatchNormalization())
        model.add(layers.Dense(16, activation='relu', name='deep_features'))
        model.add(layers.Dense(self.num_classes, activation='softmax'))

        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        self.dnn_model = model
        return model

    def train(self, X_train, X_test, y_train, y_test, epochs=10, batch_size=32):
        """Train both PNN and SRC, then select the better model"""
        if self.dnn_model is None:
            self.build_pnn()

        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        # Train PNN
        self.dnn_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=2
        )

        _, dnn_acc = self.dnn_model.evaluate(X_test, y_test, verbose=0)

        # Train SRC (Sparse Representation Classifier)
        self.SRC_model.fit(X_train, y_train)
        y_pred_rf = self.SRC_model.predict(X_test)
        rf_acc = accuracy_score(y_test, y_pred_rf)

        # Select the best model
        if rf_acc > dnn_acc:
            self.final_model = self.SRC_model
            y_pred = y_pred_rf
            model_type = "SRC"
        else:
            self.final_model = self.dnn_model
            y_pred_proba = self.dnn_model.predict(X_test, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            model_type = "PNN"

        encoders = {}
        encoders_path = "models/encoders.pkl"

        if os.path.exists(encoders_path):
            encoders = joblib.load(encoders_path)
            print("✅ Loaded encoders:", list(encoders.keys()))
        else:
            print("⚠️ Encoder file not found, proceeding without decoding.")

        # Generate classification reports for each target
        print(f"\n📊 Classification Report for Target: {self.target_column}")

        le = encoders.get(self.target_column, None)

        if le is not None:
            target_labels = le.classes_
            cr = classification_report(y_test, y_pred,target_names=target_labels, zero_division=0)
        else:            
            cr = classification_report(y_test, y_pred, zero_division=0)


        # Evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)

        return {
            'selected_model': model_type,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm.tolist(),
            'classification_report': cr
        }

    def save_model(self, path):
        """Save the final selected model"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if isinstance(self.final_model, keras.Model):
            self.final_model.save(path)
        else:
            joblib.dump(self.final_model, path)

    def load_model(self, path):
        """Load the saved model"""
        if os.path.exists(path):
            if path.endswith('.h5'):
                self.final_model = keras.models.load_model(path)
            elif path.endswith('.pkl'):
                self.final_model = joblib.load(path)
            else:
                raise ValueError("Unsupported model format. Use .h5 or .pkl")
            return True
        return False

    def predict(self, X):
        """Predict using the selected model"""
        if self.final_model is None:
            raise ValueError("Model not trained or loaded.")
        if isinstance(self.final_model, keras.Model):
            y_pred_proba = self.final_model.predict(X, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred = self.final_model.predict(X)
        return y_pred

def train_all_models(data_processor, target_column):
    """Train all models for a specific target column"""
    df = data_processor.load_data()
    df = data_processor.preprocess_data(df)
    X, y = data_processor.get_xy(df, target_column)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
    X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)


    # Train classical ML classifiers
    ml_classifiers = MLClassifiers()
    results = ml_classifiers.train_classifiers(X_train, X_test, y_train, y_test, target_column)
    ml_classifiers.save_models(results, target_column)
    
    # Train Probabilistic Ensemble DL if TensorFlow is available
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.apply(pd.to_numeric, errors='coerce').fillna(0)
        X_test = X_test.apply(pd.to_numeric, errors='coerce').fillna(0)

    # ✅ Encode labels if they are strings
    if not np.issubdtype(y_train.dtype, np.number):
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)
        y_test = le.transform(y_test)

    # ✅ Ensure NumPy arrays
    if hasattr(X_train, "values"):
        X_train = X_train.values
        X_test = X_test.values
    y_train = np.array(y_train)
    y_test = np.array(y_test)

    num_classes = len(np.unique(y_train))
    model_path_h5 = f'models/{target_column}_Probabilistic_Ensemble_DL.h5'
    model_path_pkl = f'models/{target_column}_Probabilistic_Ensemble_DL.pkl'

    dl_model = ProbabilisticEnsembleDL(input_dim=X_train.shape[1], num_classes=num_classes,target_column=target_column)

    # Load existing model if available
    if os.path.exists(model_path_h5) or os.path.exists(model_path_pkl):
        load_success = dl_model.load_model(model_path_h5 if os.path.exists(model_path_h5) else model_path_pkl)
        if load_success:
            print(f"✅ Loaded pre-trained Probabilistic Ensemble DL model for {target_column}")
        else:
            print(f"⚠️ Failed to load existing model, retraining...")
            dl_results = dl_model.train(X_train, X_test, y_train, y_test)
    else:
        print(f"🧠 Training new Probabilistic Ensemble DL model for {target_column}...")
        dl_results = dl_model.train(X_train, X_test, y_train, y_test)

    # Evaluate and Save Best Model
    print(f"🔍 Evaluating best model (PNN or SRC) for {target_column}...")
    selected_model = dl_results['selected_model']
    print(f"🏆 Best performing model: {selected_model}")

    if selected_model == "PNN":
        dl_model.save_model(model_path_h5)
    else:
        dl_model.save_model(model_path_pkl)

    results['Probabilistic Ensemble DL'] = dl_results

    # Save results summary
    results_summary = {}
    for name, res in results.items():
        results_summary[name] = {
            'accuracy': float(res['accuracy']),
            'precision': float(res['precision']),
            'recall': float(res['recall']),
            'f1_score': float(res['f1_score']),
            'confusion_matrix': res['confusion_matrix'],
            'classification_report': res['classification_report']
        }
    
    with open(f'models/{target_column}_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    return results_summary
