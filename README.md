# A Self-supervised Deep Riemannian Representation to Classify Parkinsonian Fixational Patterns

This repository contains the code for the paper: **"A self-supervised deep Riemannian representation to classify parkinsonian fixational patterns."**

## Overview
The method pipeline described in the paper encompasses:
1. Video recordings of eye fixation.
2. Extraction of spatio-temporal slices from videos.
3. Feature extraction using pretrained CNNs.
4. Construction of covariance descriptors (SPD matrices).
5. Training a Riemannian SPD autoencoder.
6. Extraction of SPD embeddings.
7. Classification using standard ML models.

## Repository Structure
- `src/`: Source code including utilities and model definitions.
  - `src/models/torchspdnet_gpu/`: Custom PyTorch layers for SPD matrices on GPU.
  - `src/data/`: Utilities for handling data logic (splitting, indexing).
- `notebooks/`: Jupyter notebooks used for data exploration, model training, and evaluation.
  - `training/`: Main notebooks for SPD autoencoder and classification.
  - `archived/`: Old or experimental architectures.
- `container/`: Docker environment setup files and docker-compose configurations.
- `experiments/`: Output directory containing weights, logs, images, and experiment results. (Ignored in Git).

## Standard Setup (Local Environment)
It is recommended to use a virtual environment or conda environment on a GPU-enabled machine.

```bash
# Install dependencies
pip install -r requirements.txt
```

## Docker Setup (Containerized)
For reproducible execution, you can run the pipeline inside a Docker container configured for GPU access. The configuration mounts the repository and datasets into the container.

1. Review and modify `.env` (located at the root) to map the source and dataset directories appropriately on your host machine:
   ```env
   PROJECT_DIR=./
   DATASETS_DIR=./Datasets/
   ```

2. Build and launch the container from the root directory:
   ```bash
   cd container/
   docker compose up -d
   ```

3. Enter the container to run your scripts or start the Jupyter server:
   ```bash
   docker exec -it oculomotor_aespd_v2 bash
   ```

## Running the Code
Begin by examining the `notebooks/training/` directory, which contains the main pipeline implementations:
- `AAA_Total_Classification.ipynb`
- `AAAA_SPDNet_5kfold_MSE*.ipynb`

To start a Jupyter server from the root directory (either locally or inside the Docker container):
```bash
jupyter notebook notebooks/
```