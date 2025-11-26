import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
import joblib   # Used to save models 
import matplotlib.pyplot as plt
import seaborn as sns   # Used to plot heatmap
import json # Used to access patients dataset 
import os

def load_dataset(processed_dir, dataset_file):
    with open(dataset_file) as f:
        dataset = json.load(f)

    X = []
    y = []

    for dict in dataset:
        subject_id = dict["id"]        
        npy_file = os.path.join(processed_dir, f"{subject_id}.npy")
        slice_2d = np.load(npy_file)        
        X.append(slice_2d)
        y.append(dict["label"])

    X = np.array(X)  
    
    # Flatten image matrix of 128x128 pixels into 
    # an array of len 16384 features
    X = X.reshape(len(X), -1)
    
    y = np.array(y)  
    return X, y

def get_models(n_components=0.95):
    models = {}

    models["LogReg"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42))
    ])

    models["RandomForest"] = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])

    models["SVM_PCA"] = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components)),
        ("clf", SVC(kernel="rbf", probability=True, random_state=42))
    ])

    return models

def train_evaluate(X, y, models_to_run, save_models_dir, plot_dir, test_size=0.2, random_state=42):       
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    for name, model in models_to_run.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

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

        # Save model
        if save_models_dir:
            save_models_dir = Path(save_models_dir)
            save_models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, save_models_dir / f"{name}.joblib")
            print(f"Saved model {name} to {save_models_dir}")

if __name__ == "__main__":
    X, y = load_dataset("./output/processed", "./output/processed/dataset.json")

    train_evaluate(
        X, y,
        models_to_run=get_models(),
        save_models_dir="./output/models",
        plot_dir="./output/plots"
    )
