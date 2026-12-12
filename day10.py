
import numpy as np
import gzip
import urllib.request
import os
import struct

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


X_train = load_images("mnist_data/train-images-idx3-ubyte.gz")[:10000]
Y_train = load_labels("mnist_data/train-labels-idx1-ubyte.gz")[:10000]

X_test = load_images("mnist_data/t10k-images-idx3-ubyte.gz")[:2000]
Y_test = load_labels("mnist_data/t10k-labels-idx1-ubyte.gz")[:2000]

# Normalize and transpose
X_train = X_train.T.astype(np.float32) / 255.0
X_test = X_test.T.astype(np.float32) / 255.0


# 3. One-hot encoding
def one_hot(Y):
    result = np.zeros((10, Y.size))
    result[Y, np.arange(Y.size)] = 1
    return result

Y_train = one_hot(Y_train)


# 4. Initialize weights
np.random.seed(42)

W1 = np.random.randn(128, 784) * np.sqrt(2 / 784)
b1 = np.zeros((128, 1))

W2 = np.random.randn(10, 128) * np.sqrt(2 / 128)
b2 = np.zeros((10, 1))


# 5. Activation functions
def ReLU(Z):
    return np.maximum(0, Z)

def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    exp = np.exp(Z)
    return exp / np.sum(exp, axis=0, keepdims=True)


# 6. Forward propagation
def forward(X):
    Z1 = W1 @ X + b1
    A1 = ReLU(Z1)

    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)

    return Z1, A1, A2


# 7. Backpropagation
def backward(X, Y, Z1, A1, A2):
    m = X.shape[1]

    dZ2 = A2 - Y
    dW2 = (dZ2 @ A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dZ1 = (W2.T @ dZ2) * (Z1 > 0)
    dW1 = (dZ1 @ X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return dW1, db1, dW2, db2


# 8. Training
learning_rate = 0.1
epochs = 5
batch_size = 64

for epoch in range(epochs):

    indices = np.random.permutation(X_train.shape[1])

    X_shuffled = X_train[:, indices]
    Y_shuffled = Y_train[:, indices]

    for start in range(0, X_train.shape[1], batch_size):

        end = start + batch_size

        X_batch = X_shuffled[:, start:end]
        Y_batch = Y_shuffled[:, start:end]

        Z1, A1, A2 = forward(X_batch)

        dW1, db1, dW2, db2 = backward(
            X_batch, Y_batch, Z1, A1, A2
        )

        W1 -= learning_rate * dW1
        b1 -= learning_rate * db1
        W2 -= learning_rate * dW2
        b2 -= learning_rate * db2

    _, _, predictions = forward(X_train)

    accuracy = np.mean(
        np.argmax(predictions, axis=0) ==
        np.argmax(Y_train, axis=0)
    )

    print(f"Epoch {epoch + 1}: Accuracy = {accuracy * 100:.2f}%")


# 9. Testing
_, _, test_predictions = forward(X_test)

predicted_labels = np.argmax(test_predictions, axis=0)

test_accuracy = np.mean(predicted_labels == Y_test)

print("\nFinal Test Accuracy:",
      round(test_accuracy * 100, 2), "%")

