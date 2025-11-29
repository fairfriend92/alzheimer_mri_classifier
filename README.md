# Alzheimer MRI Classifier

This project trains and evaluates machine learning models for **Alzheimer’s disease detection from MRI scans**.  
The pipeline includes automatic dataset downloading (OASIS), preprocessing, model training, evaluation, and generation of diagnostic plots and metrics.

The project supports:

- **Automatic MRI dataset download + extraction** (OASIS cross-sectional)
- **Preprocessing pipeline** for MRI volumes
- **Training & evaluation** of classical ML 
- **Saving trained models**
- **Generating diagnostic outputs**:
  - SVM grid search parameters and accuracy stored in pandas dataframes 
  - Confusion matrices
  - ROC curves
- **Full reproducibility with Docker**

## Project Structure

```
alzheimer_mri_classifier/
|
|__ src/
|   |__ train_evaluate.py
|   |__ data_download.py
|   |__ preprocessing.py
|
|__ data/
|   |__ raw/               	# downloaded OASIS archives + extracted data
|   |__ processed/         	# preprocessed MRI numpy arrays
|
|__ outputs/
|   |__ plots/
|   |__ models/				# trained models stored as joblib
|   |__ dataframes/			# SVM grid parameters and accuracy 
|
|__ requirements.txt
|__ Dockerfile

All folders are created automatically by the Python scripts.
```

## Requirements

- Python **3.10+**
- pip
- (optional) **Docker Desktop** for containerized training

## Automatic Dataset Download (OASIS)

The script `data_download.py` automatically downloads the requested number of OASIS discs and extracts them into:

data/raw/

If a file is already present, the download is skipped.

---

# Docker Usage

Docker provides a fully reproducible environment for dataset download, preprocessing, and training.

## Build the Docker Image

```
docker build -t alzheimer_mri_classifier .
```

If you want to publish the image:

```
docker tag alzheimer_mri_classifier mydockerhub/alzheimer_mri_classifier:latest
```

The project is also available as a Docker image on Docker Hub:

[![Docker Pulls](https://img.shields.io/docker/pulls/fairfriend92/alzheimer_mri_classifier)](https://hub.docker.com/r/fairfriend92/alzheimer_mri_classifier)

Pull the image:

```powershell
docker pull fairfriend92/alzheimer_mri_classifier:latest
```

## Running the Container (with mounted output)

```
docker run --rm \
  -v ${PWD}/output:/alzheimer_mri_classifier_app/output \
  alzheimer_mri_classifier
```

Since these directory is mounted, results appear on your local machine as well.

## Passing Arguments 

You can pass an integer number between 1 and 12 to specify the number of OASIS dataset discs 
to download. For example, to download 3 discs:

```
docker run --rm \
  -v ${PWD}/output:/alzheimer_mri_classifier_app/output \
  alzheimer_mri_classifier 3
```
  
Each disc is roughly 1.3 GB in size.

---

# Using a Python Virtual Environment (venv)

## Create and activate a virtual environment in Windows 

```
python -m venv .venv
.venv/bin/Script/Activate.ps1 
```

## Install dependencies

```
pip install -r requirements.txt
```

## Run training

```
python src/train_evaluate.py n_discs
```

Where n_discs is the number of OASIS discs you want to download

## Deactivate venv

```
deactivate
```
