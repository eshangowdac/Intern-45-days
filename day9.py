
import numpy as np

# XOR dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

Y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# Set random seed
np.random.seed(42)

# Network architecture: 2 input, 4 hidden, 1 output
W1 = np.random.randn(2, 4) * 0.5
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1) * 0.5
b2 = np.zeros((1, 1))

# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Training
learning_rate = 0.5
epochs = 10000
m = X.shape[0]

for epoch in range(epochs):

    # Forward propagation
    Z1 = np.dot(X, W1) + b1
    A1 = sigmoid(Z1)

    Z2 = np.dot(A1, W2) + b2
    A2 = sigmoid(Z2)

    # Calculate loss
    epsilon = 1e-8
    loss = -np.mean(
        Y * np.log(A2 + epsilon) +
        (1 - Y) * np.log(1 - A2 + epsilon)
    )

    # Backpropagation
    dZ2 = A2 - Y
    dW2 = np.dot(A1.T, dZ2) / m
    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dZ1 = np.dot(dZ2, W2.T) * A1 * (1 - A1)
    dW1 = np.dot(X.T, dZ1) / m
    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    # Update weights and biases
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    if epoch % 2000 == 0:
        print("Epoch:", epoch, "Loss:", loss)

# Test the trained network
print("\nPredictions:")
predictions = sigmoid(sigmoid(np.dot(X, W1) + b1) @ W2 + b2)
print(np.round(predictions, 3))

print("\nFinal Output:")
print((predictions >= 0.5).astype(int))
