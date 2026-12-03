
import numpy as np


def relu(z):
    return np.maximum(z, 0)


def relu_derivative(x):
    return np.where(x > 0, 1.0, 0.0)


class Neural_Network:

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size=1,
        learning_rate=0.001
    ):

        self.learning_rate = learning_rate

        # He weight initialisation
        self.W1 = np.random.randn(
            input_size, hidden_size
        ) * np.sqrt(2.0 / input_size)

        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(
            hidden_size, output_size
        ) * np.sqrt(2.0 / hidden_size)

        self.b2 = np.zeros((1, output_size))

    # ======================================
    # FORWARD PROPAGATION
    # ======================================

    def forward_propagation(self, X):

        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = relu(self.z1)

        self.z2 = np.dot(self.a1, self.W2) + self.b2

        # Linear output for regression
        self.a2 = self.z2

        return self.a2

    # ======================================
    # BACKWARD PROPAGATION
    # ======================================

    def backward_propagation(self, X, y):

        m = X.shape[0]

        # Output layer gradient
        dZ2 = 2.0 * (self.a2 - y) / (m * y.shape[1])

        dW2 = np.dot(self.a1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Hidden layer gradient
        dA1 = np.dot(dZ2, self.W2.T)

        dZ1 = dA1 * relu_derivative(self.z1)

        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # Gradient descent updates
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2

    # ======================================
    # TRAINING
    # ======================================

    def train(self, X, y, epochs=500):

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if y.ndim == 1:
            y = y.reshape(-1, 1)

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must have the same number of samples."
            )

        if X.shape[1] != self.W1.shape[0]:
            raise ValueError("Input dimensions do not match.")

        if y.shape[1] != self.W2.shape[1]:
            raise ValueError("Output dimensions do not match.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data contains NaN or infinity.")

        if epochs <= 0:
            raise ValueError("Epochs must be positive.")

        history = []

        for epoch in range(epochs):

            # Forward propagation
            predictions = self.forward_propagation(X)

            # Mean Squared Error
            loss = np.mean((predictions - y) ** 2)

            history.append(loss)

            # Backpropagation
            self.backward_propagation(X, y)

            if (epoch + 1) % 10 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"| Loss: {loss:.6f}"
                )

        return history

    # ======================================
    # PREDICTION
    # ======================================

    def predict(self, X):

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[1] != self.W1.shape[0]:
            raise ValueError("Invalid input dimensions.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Input contains NaN or infinity.")

        return self.forward_propagation(X)
