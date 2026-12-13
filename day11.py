
import numpy as np
import gzip
import urllib.request
import os
import struct
import matplotlib.pyplot as plt

# 1. Download MNIST dataset
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]

os.makedirs("mnist_data", exist_ok=True)

for file in FILES:
    path = os.path.join("mnist_data", file)

    if not os.path.exists(path):
        print("Downloading:", file)
        urllib.request.urlretrieve(BASE_URL + file, path)


# 2. Load MNIST data
def load_images(filename):
    with gzip.open(filename, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(count, rows * cols)


def load_labels(filename):
    with gzip.open(filename, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


X = load_images("mnist_data/train-images-idx3-ubyte.gz")[:10000]
Y = load_labels("mnist_data/train-labels-idx1-ubyte.gz")[:10000]

X_test = load_images("mnist_data/t10k-images-idx3-ubyte.gz")[:2000]
Y_test = load_labels("mnist_data/t10k-labels-idx1-ubyte.gz")[:2000]

X = X.T.astype(np.float32) / 255.0
X_test = X_test.T.astype(np.float32) / 255.0


# 3. Split training and validation data
np.random.seed(42)

indices = np.random.permutation(X.shape[1])
X = X[:, indices]
Y = Y[indices]

split = int(0.8 * X.shape[1])

X_train = X[:, :split]
Y_train = Y[:split]

X_val = X[:, split:]
Y_val = Y[split:]


# 4. One-hot encoding
def one_hot(Y):
    result = np.zeros((10, Y.size))
    result[Y, np.arange(Y.size)] = 1
    return result


Y_train = one_hot(Y_train)
Y_val = one_hot(Y_val)


# 5. Initialize weights
def initialize_parameters():
    np.random.seed(42)

    W1 = np.random.randn(128, 784) * np.sqrt(2 / 784)
    b1 = np.zeros((128, 1))

    W2 = np.random.randn(10, 128) * np.sqrt(2 / 128)
    b2 = np.zeros((10, 1))

    return W1, b1, W2, b2


# 6. Activation functions
def ReLU(Z):
    return np.maximum(0, Z)


def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    exp = np.exp(Z)
    return exp / np.sum(exp, axis=0, keepdims=True)


# 7. Forward propagation
def forward(X, W1, b1, W2, b2, dropout_rate=0, training=False):

    Z1 = W1 @ X + b1
    A1 = ReLU(Z1)

    dropout_mask = None

    if training and dropout_rate > 0:
        dropout_mask = (
            np.random.rand(*A1.shape) > dropout_rate
        ) / (1 - dropout_rate)

        A1 = A1 * dropout_mask

    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)

    return Z1, A1, A2, dropout_mask


# 8. Backpropagation with L2 regularisation
def backward(X, Y, Z1, A1, A2, W1, W2,
             dropout_mask, l2_lambda):

    m = X.shape[1]

    dZ2 = A2 - Y

    dW2 = (dZ2 @ A1.T) / m + (l2_lambda / m) * W2
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dA1 = W2.T @ dZ2

    if dropout_mask is not None:
        dA1 = dA1 * dropout_mask

    dZ1 = dA1 * (Z1 > 0)

    dW1 = (dZ1 @ X.T) / m + (l2_lambda / m) * W1
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return dW1, db1, dW2, db2


# 9. Calculate loss
def calculate_loss(Y, predictions, W1, W2, l2_lambda):

    m = Y.shape[1]

    cross_entropy = -np.sum(
        Y * np.log(predictions + 1e-8)
    ) / m

    regularization = (
        l2_lambda / (2 * m)
    ) * (np.sum(W1 ** 2) + np.sum(W2 ** 2))

    return cross_entropy + regularization


# 10. Calculate accuracy
def calculate_accuracy(X, Y, W1, b1, W2, b2):

    _, _, predictions, _ = forward(
        X, W1, b1, W2, b2
    )

    predicted_labels = np.argmax(predictions, axis=0)

    actual_labels = np.argmax(Y, axis=0)

    return np.mean(predicted_labels == actual_labels)


# 11. Train model
def train_model(name, l2_lambda=0, dropout_rate=0):

    print("\nTraining:", name)

    W1, b1, W2, b2 = initialize_parameters()

    learning_rate = 0.1
    epochs = 10
    batch_size = 64

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    for epoch in range(epochs):

        indices = np.random.permutation(X_train.shape[1])

        X_shuffled = X_train[:, indices]
        Y_shuffled = Y_train[:, indices]

        for start in range(0, X_train.shape[1], batch_size):

            end = start + batch_size

            X_batch = X_shuffled[:, start:end]
            Y_batch = Y_shuffled[:, start:end]

            Z1, A1, A2, mask = forward(
                X_batch, W1, b1, W2, b2,
                dropout_rate, training=True
            )

            dW1, db1, dW2, db2 = backward(
                X_batch, Y_batch, Z1, A1, A2,
                W1, W2, mask, l2_lambda
            )

            W1 -= learning_rate * dW1
            b1 -= learning_rate * db1

            W2 -= learning_rate * dW2
            b2 -= learning_rate * db2

        # Training loss and accuracy
        _, _, train_predictions, _ = forward(
            X_train, W1, b1, W2, b2
        )

        train_loss = calculate_loss(
            Y_train, train_predictions, W1, W2, l2_lambda
        )

        train_acc = calculate_accuracy(
            X_train, Y_train, W1, b1, W2, b2
        )

        # Validation loss and accuracy
        _, _, val_predictions, _ = forward(
            X_val, W1, b1, W2, b2
        )

        val_loss = calculate_loss(
            Y_val, val_predictions, W1, W2, 0
        )

        val_acc = calculate_accuracy(
            X_val, Y_val, W1, b1, W2, b2
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Train Accuracy: {train_acc * 100:.2f}% | "
            f"Val Accuracy: {val_acc * 100:.2f}%"
        )

    return W1, b1, W2, b2, history


# 12. Run three experiments

baseline = train_model("Normal Model")

l2_model = train_model(
    "L2 Regularisation",
    l2_lambda=0.1
)

dropout_model = train_model(
    "Dropout",
    dropout_rate=0.2
)


# 13. Compare learning curves

models = [
    ("Normal", baseline[4]),
    ("L2 Regularisation", l2_model[4]),
    ("Dropout", dropout_model[4])
]

plt.figure(figsize=(10, 5))

for name, history in models:
    plt.plot(history["train_loss"], label=name + " Train")
    plt.plot(history["val_loss"], linestyle="--",
             label=name + " Validation")

plt.title("Learning Curve - Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.savefig("day11_loss.png")
plt.show()


# 14. Compare accuracy curves

plt.figure(figsize=(10, 5))

for name, history in models:
    plt.plot(history["train_acc"], label=name + " Train")
    plt.plot(history["val_acc"], linestyle="--",
             label=name + " Validation")

plt.title("Learning Curve - Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.savefig("day11_accuracy.png")
plt.show()


# 15. Final test evaluation

print("\nFINAL TEST RESULTS")

for name, model in [
    ("Normal Model", baseline),
    ("L2 Regularisation", l2_model),
    ("Dropout", dropout_model)
]:

    W1, b1, W2, b2, history = model

    Y_test_onehot = one_hot(Y_test)

    accuracy = calculate_accuracy(
        X_test, Y_test_onehot, W1, b1, W2, b2
    )

    print(f"{name}: {accuracy * 100:.2f}%")

print("\nDay 11 completed successfully!")
