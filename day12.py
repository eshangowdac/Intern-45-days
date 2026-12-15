
# 11. Train model using different optimizers

def train_model(optimizer="sgd"):

    print("\nTraining using:", optimizer.upper())

    W1, b1, W2, b2 = initialize_parameters()

    params = {
        "W1": W1, "b1": b1,
        "W2": W2, "b2": b2
    }

    # Learning rates
    if optimizer == "sgd":
        learning_rate = 0.1
    elif optimizer == "momentum":
        learning_rate = 0.01
    else:
        learning_rate = 0.001

    epochs = 10
    batch_size = 64

    beta = 0.9
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8

    # Momentum values
    velocity = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    # Adam values
    m = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    v = {
        key: np.zeros_like(value)
        for key, value in params.items()
    }

    t = 0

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

            # Forward propagation
            Z1, A1, A2, mask = forward(
                X_batch,
                params["W1"], params["b1"],
                params["W2"], params["b2"]
            )

            # Backpropagation
            dW1, db1, dW2, db2 = backward(
                X_batch, Y_batch, Z1, A1, A2,
                params["W1"], params["W2"],
                mask, 0
            )

            gradients = {
                "W1": dW1, "b1": db1,
                "W2": dW2, "b2": db2
            }

            # Mini-batch SGD
            if optimizer == "sgd":

                for key in params:
                    params[key] -= (
                        learning_rate * gradients[key]
                    )

            # SGD with Momentum
            elif optimizer == "momentum":

                for key in params:
                    velocity[key] = (
                        beta * velocity[key] + gradients[key]
                    )

                    params[key] -= (
                        learning_rate * velocity[key]
                    )

            # Adam Optimizer
            elif optimizer == "adam":

                t += 1

                for key in params:

                    m[key] = (
                        beta1 * m[key]
                        + (1 - beta1) * gradients[key]
                    )

                    v[key] = (
                        beta2 * v[key]
                        + (1 - beta2) * gradients[key] ** 2
                    )

                    # Bias correction
                    m_corrected = m[key] / (1 - beta1 ** t)
                    v_corrected = v[key] / (1 - beta2 ** t)

                    params[key] -= (
                        learning_rate * m_corrected
                        / (np.sqrt(v_corrected) + epsilon)
                    )

        # Calculate training loss
        _, _, train_predictions, _ = forward(
            X_train,
            params["W1"], params["b1"],
            params["W2"], params["b2"]
        )

        train_loss = calculate_loss(
            Y_train, train_predictions,
            params["W1"], params["W2"], 0
        )

        # Calculate validation loss
        _, _, val_predictions, _ = forward(
            X_val,
            params["W1"], params["b1"],
            params["W2"], params["b2"]
        )

        val_loss = calculate_loss(
            Y_val, val_predictions,
            params["W1"], params["W2"], 0
        )

        # Calculate accuracy
        train_acc = calculate_accuracy(
            X_train, Y_train,
            params["W1"], params["b1"],
            params["W2"], params["b2"]
        )

        val_acc = calculate_accuracy(
            X_val, Y_val,
            params["W1"], params["b1"],
            params["W2"], params["b2"]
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

    return (
        params["W1"], params["b1"],
        params["W2"], params["b2"], history
    )


# 12. Train using three optimizers

sgd_model = train_model("sgd")

momentum_model = train_model("momentum")

adam_model = train_model("adam")


# 13. Compare training and validation loss

models = [
    ("Mini-batch SGD", sgd_model[4]),
    ("Momentum", momentum_model[4]),
    ("Adam", adam_model[4])
]

plt.figure(figsize=(10, 5))

for name, history in models:
    plt.plot(history["train_loss"], label=name + " Train")
    plt.plot(
        history["val_loss"],
        linestyle="--",
        label=name + " Validation"
    )

plt.title("Day 12 - Optimizer Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig("day12_loss.png")
plt.show()


# 14. Compare accuracy

plt.figure(figsize=(10, 5))

for name, history in models:
    plt.plot(history["train_acc"], label=name + " Train")
    plt.plot(
        history["val_acc"],
        linestyle="--",
        label=name + " Validation"
    )

plt.title("Day 12 - Optimizer Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig("day12_accuracy.png")
plt.show()


# 15. Final test evaluation

print("\nFINAL TEST RESULTS")

Y_test_onehot = one_hot(Y_test)

for name, model in [
    ("Mini-batch SGD", sgd_model),
    ("Momentum", momentum_model),
    ("Adam", adam_model)
]:

    W1, b1, W2, b2, history = model

    accuracy = calculate_accuracy(
        X_test, Y_test_onehot,
        W1, b1, W2, b2
    )

    print(f"{name}: {accuracy * 100:.2f}%")

print("\nDay 12 completed successfully!")
