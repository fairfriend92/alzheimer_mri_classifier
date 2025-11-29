import numpy as np
import joblib   # Used to save models 
import matplotlib.pyplot as plt
import seaborn as sns   # Used to plot heatmap
import pandas as pd
import json # Used to access patients dataset 
import os
import sys 

from data_download import download_oasis
from preprocessing import preprocess_all

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def load_dataset(processed_dir, dataset_file):
    print("Loading dataset...")
    
    try:
        with open(dataset_file) as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print(f"Error: {dataset_file} not found")
        sys.exit(1)  

    X = []
    y = []

    for dict in dataset:
        subject_id = dict["id"]        
        npy_file = os.path.join(processed_dir, f"{subject_id}.npy")
        try:
            slice_2d = np.load(npy_file)
        except FileNotFoundError:
            print(f"Error: {npy_file} not found")
            sys.exit(1)        
        X.append(slice_2d)
        y.append(dict["label"])

    X = np.array(X)  
    
    # Flatten image matrix of 128x128 pixels into 
    # an array of len 16384 features
    X = X.reshape(len(X), -1)
    
    y = np.array(y)  
    return X, y

def get_models():
    models = {}

    models["LogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42))
    ])

    models["RandomForest"] = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA()),
        ("svm", SVC())
    ])
    
    param_grid = {
                'pca__n_components': np.arange(0.1, 0.99, 0.1),
                'svm__C': [0.1, 1, 10, 100],
                'svm__gamma': ['scale', 'auto', 0.001, 0.0001],
                'svm__kernel': ['rbf'],
                'svm__class_weight': ['balanced'],
                'svm__random_state': [42],
                'svm__probability' : [True]
            }

    models["GridSVM_PCA"] = GridSearchCV(
        svm,
        param_grid,
        scoring='accuracy',
        n_jobs=-1,
        verbose=0,        
        cv=5
    )            

    return models

def train_evaluate(X, y, models_to_run, save_models_dir, plot_dir, df_dir, 
                   test_size=0.2, random_state=42):       
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    for name, model in models_to_run.items():
        print(f"\nTraining {name}...")
                  
        model.fit(X_train, y_train)
        
        # Create and print datafram with grid results 
        if name == "GridSVM_PCA":
            results_df = pd.DataFrame(model.cv_results_)
            cols_of_interest = [
                'params', 
                'mean_test_score', 
                'std_test_score', 
                'rank_test_score'
            ]
            summary_df = results_df[cols_of_interest].sort_values('rank_test_score')
            df_dir = Path(df_dir)
            df_dir.mkdir(parents=True, exist_ok=True)
            df_file = os.path.join(df_dir, "grid_svm_df.csv")
            summary_df.to_csv(df_file, 
                  index=False, 
                  float_format='%.6f',  
                  encoding='utf-8')

        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # For SVM PCA inverts probabilities between the two classes 
        if name == "GridSVM_PCA":
            y_prob = 1 - y_prob

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        print(f"{name} - Accuracy: {acc:.4f}, F1-score: {f1:.4f}, AUC: {auc:.4f}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        if plot_dir:
            plot_dir = Path(plot_dir)
            plot_dir.mkdir(parents=True, exist_ok=True)
            plt.figure(figsize=(5,5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
            plt.title(f"Confusion Matrix {name}")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            plt.savefig(plot_dir / f"confusion_matrix_{name}.png")
            plt.close()
            
        # ROC Curve
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        if plot_dir:
            plt.figure(figsize=(6,6))
            plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
            plt.plot([0, 1], [0, 1], linestyle="--")
            
            plt.title(f"ROC Curve - {name}")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.legend(loc="lower right")

            plt.savefig(plot_dir / f"roc_{name}.png")
            plt.close()

        # Save model
        if save_models_dir:
            save_models_dir = Path(save_models_dir)
            save_models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, save_models_dir / f"{name}.joblib")
            print(f"Saved model {name} to {save_models_dir}")

if __name__ == "__main__": 
    my_n_discs = None
    if len(sys.argv) > 1:
        my_n_discs = int(sys.argv[1])
        my_n_discs = min(12, my_n_discs) # Oasis has only 12 discs of data 
        
    if my_n_discs is not None and my_n_discs > 0:    
        download_oasis(n_discs=my_n_discs)
        preprocess_all(n_discs=my_n_discs)
    
    X, y = load_dataset("./data/processed", "./data/processed/dataset.json")

    train_evaluate(
        X, y,
        models_to_run=get_models(),
        save_models_dir="./output/models",
        plot_dir="./output/plots",
        df_dir="./output/dataframes"
    )
