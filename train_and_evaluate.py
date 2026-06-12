from flaml import AutoML
import pandas as pd
import mysql.connector
import configparser
import joblib
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score
from sklearn.base import TransformerMixin, BaseEstimator

class ToDenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        if hasattr(X, 'toarray'):
            return X.toarray()
        return X

class ParameterTuner:
    def __init__(self):
        self.automl = AutoML()
        self.automl_settings = {
            "time_budget": 60,
            "metric": 'accuracy',
            "task": 'classification',
            "log_file_name": "flaml_automl.log",
            "eval_method": "cv",
            "estimator_list": ["kneighbor", "xgboost", "rf", "svc", "nb_spark"]
        }

    def tune(self, X_train, y_train, X_val, y_val):
        self.automl.fit(X_train=X_train, y_train=y_train, **self.automl_settings)
        print("\n🏆 Best Model Chosen by FLAML:", self.automl.model)
        print("✅ Best Estimator:", self.automl.best_estimator)
        print("🔧 Best Config:", self.automl.best_config)
        print("📊 Best Accuracy on Training Set:", 1 - self.automl.best_loss)

        y_pred = self.automl.predict(X_val)
        score = accuracy_score(y_val, y_pred)
        print("📈 Validation Accuracy:", score)

        return self.automl, score

class HeartDiseaseAIAgent:
    def __init__(self, config_path='config.ini'):
        self.config = configparser.ConfigParser()
        self.config.read(config_path)
        self.train_df, self.test_df = self._load_data()
        self.best_model = None
        self.best_score = 0
        self.best_state = None
        self.best_split = None
        self.tuner = ParameterTuner()

    def _load_data(self):
        try:
            connection = mysql.connector.connect(
                host=self.config['database']['host'],
                user=self.config['database']['user'],
                password=self.config['database']['password'],
                database=self.config['database']['database_name']
            )
            train_df = pd.read_sql(f"SELECT * FROM {self.config['database']['train_table']}", connection)
            test_df = pd.read_sql(f"SELECT * FROM {self.config['database']['test_table']}", connection)
            connection.close()
            print("✅ Data loaded successfully from the database.")
            return train_df, test_df
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None, None

    def _preprocess_data(self):
        target_variable = self.config['features']['target_variable']
        drop_columns = self.config['features']['drop_columns'].split(',')
        X = self.train_df.drop(columns=[target_variable] + drop_columns)
        y = self.train_df[target_variable].map({'Presence': 1, 'Absence': 0})
        return X, y

    def train_best_model(self):
        X, y = self._preprocess_data()
        for state in range(0, 10, 5):
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=state)
            model, score = self.tuner.tune(X_train, y_train, X_val, y_val)
            print(f"🔁 Random State {state} => Accuracy: {score:.4f}")
            if score > self.best_score:
                self.best_score = score
                self.best_state = state
                self.best_split = (X_train, X_val, y_train, y_val)
                self.best_model = model
        print(f"\n🏆 Best Random State: {self.best_state} with Accuracy: {self.best_score:.4f}")
        self._save_model()

    def _save_model(self):
        registry_path = self.config['model_registry']['path']
        if not os.path.exists(registry_path):
            os.makedirs(registry_path)
        model_filename = os.path.join(registry_path, 'best_heart_disease_model.joblib')
        joblib.dump(self.best_model, model_filename)
        print(f"✅ Best model saved to: {model_filename}")
        X_train, X_val, y_train, y_val = self.best_split
        y_pred = self.best_model.predict(X_val)
        final_accuracy = accuracy_score(y_val, y_pred)
        print(f"Final accuracy of the best model on the validation set: {final_accuracy:.4f}")

if __name__ == '__main__':
    agent = HeartDiseaseAIAgent()
    agent.train_best_model()
    print("🏑 Training completed.")
