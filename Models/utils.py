import numpy as np
import matplotlib.pyplot as plt

# Randomly split data into training, validation and test sets
def split_data(X, y, train_ratio=0.7, val_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))

    train_end = int(len(X) * train_ratio)
    val_end = train_end + int(len(X) * val_ratio)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    return (
        X[train_idx], y[train_idx],
        X[val_idx], y[val_idx],
        X[test_idx], y[test_idx]
    )
# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
# Standardise features using training data statistics
def normalise_data(X_train, X_val, X_test):
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return X_train, X_val, X_test, mean, std

# Compare training and validation loss across epochs
def plot_loss(train_losses, val_losses, title):
    epochs = np.arange(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training loss")
    plt.plot(epochs, val_losses, label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

# Calculate a confusion matrix for binary classification
def confusion_matrix(y, predictions):
    tn = np.sum((y == 0) & (predictions == 0))
    fp = np.sum((y == 0) & (predictions == 1))
    fn = np.sum((y == 1) & (predictions == 0))
    tp = np.sum((y == 1) & (predictions == 1))

    return np.array([[tn, fp], [fn, tp]])


# Visualise the confusion matrix
def plot_confusion_matrix(matrix, labels):
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.colorbar()

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, matrix[i, j], ha="center", va="center",
                     color="white" if matrix[i, j] > matrix.max() / 2
                     else "black")

    plt.xticks(range(len(labels)), labels)
    plt.yticks(range(len(labels)), labels)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

# Rectified linear unit activation
def relu(z):
    return np.maximum(0, z)


# Derivative of ReLU
def relu_derivative(z):
    return (z > 0).astype(float)

# Binary cross-entropy cost function
def binary_cross_entropy(y, y_pred):
    y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)

    return -np.mean(y * np.log(y_pred) +
                    (1 - y) * np.log(1 - y_pred))