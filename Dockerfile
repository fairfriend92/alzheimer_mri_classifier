FROM python:3.14-slim

# Set working directory
WORKDIR /alzheimer_mri_classifier_app

# Copy python requirements in the container
COPY requirements.txt .

# Install libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code in the container
COPY src/ ./src/

# Create folder for output, containing models, plots and dataframes
RUN mkdir /alzheimer_mri_classifier_app/output

# Disable python print buffering
ENV PYTHONUNBUFFERED=1

# Default comand when container starts
ENTRYPOINT ["python", "src/train_evaluate.py"]

# Default number of OASIS dataset discs downloaded
CMD ["3"] 