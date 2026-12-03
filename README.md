# SPC5003 Machine Learning Repository

## Overview

This repository contains completed tutorial notebooks and four machine learning models developed for the SPC5003 Machine Learning module.

The four models are implemented manually using NumPy, including the cost functions, gradient descent and backpropagation. No machine learning frameworks are used to implement these four models.

## Repository Structure

- `Models/` – Machine learning model notebooks and shared utility functions.
  - `linear_regression.ipynb`
  - `logistic_regression.ipynb`
  - `mlp.ipynb`
  - `cnn.ipynb`
  - `utils.py`
- `TutorialNotebooks/` – Completed tutorial notebooks and associated data.
- `requirements.txt` – Required Python packages.
- `summary.md` – Evaluation and discussion of model results.
- `README.md` – Repository documentation.

## Dependencies

The repository uses the following Python packages:

- NumPy – Numerical calculations and model implementation.
- Matplotlib – Data visualisation and performance plots.
- Pandas – Data handling in tutorial notebooks.
- PyTorch – Neural network implementations in tutorial notebooks.
- Jupyter – Running the notebooks.

## Installation

Clone the repository:

```bash
git clone https://github.com/gurmansinghdev/SPC5003-Machine-Learning-Repo.git
cd SPC5003-Machine-Learning-Repo
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Models

Launch Jupyter Notebook from the repository root:

```bash
jupyter notebook
```

Alternatively, open the repository in Visual Studio Code with the Python and Jupyter extensions installed.

Navigate to the `Models` folder, open the desired notebook, select the Python kernel and run all cells in order.

Each model notebook is self-contained apart from the shared functions imported from `utils.py`. The synthetic datasets are generated within the notebooks, so no external data downloads are required.

## Models

| Model | Dataset | Task | Cost Function |
|---|---|---|---|
| Linear Regression | Synthetic housing data | Property price prediction | Mean squared error |
| Logistic Regression | Synthetic student data | Pass/fail classification | Binary cross-entropy |
| Multi-layer Perceptron | Circular coordinate data | Nonlinear classification | Binary cross-entropy |
| Convolutional Neural Network | Noisy images containing T and L patterns | Image classification | Binary cross-entropy |

Each dataset contains 1000 samples divided into 70% training, 15% validation and 15% testing data.

Fixed random seeds are used for reproducibility.

## Shared Utility Functions

The `utils.py` module contains reusable functions to reduce code duplication across the model notebooks.

| Function | Purpose |
|---|---|
| `split_data()` | Split datasets into training, validation and testing sets |
| `normalise_data()` | Standardise features using training data statistics |
| `sigmoid()` | Sigmoid activation function |
| `relu()` | ReLU activation function |
| `relu_derivative()` | Derivative of ReLU for backpropagation |
| `binary_cross_entropy()` | Binary classification cost function |
| `plot_loss()` | Plot training and validation losses |
| `confusion_matrix()` | Calculate binary classification confusion matrices |
| `plot_confusion_matrix()` | Visualise confusion matrices |

Each model is implemented using a Python class containing its model parameters, prediction methods and training algorithm.

## Tutorial Notebooks

The `TutorialNotebooks` folder contains completed tutorials 1–3 and 5–10. Tutorial 4 was not conducted.

The tutorials can be run individually using Jupyter Notebook. The `data.csv` file required by Tutorial 1 is included in the same folder.

## Results

Model performance, convergence, suitability and limitations are discussed in [summary.md](summary.md). Additional plots and numerical results are included within the individual model notebooks.