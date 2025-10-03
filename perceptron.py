import numpy as np
import matplotlib.pyplot as plt

# Activation function
def activation(x):
    return 1 if x >= 0 else 0

# Perceptron model
class Perceptron:
    def __init__(self, n_inputs, lr=0.1, epochs=10):
        self.weights = np.random.rand(n_inputs)
        self.bias = np.random.rand()
        self.lr = lr
        self.epochs = epochs
        self.errors = []

    def predict(self, x):
        summation = np.dot(self.weights, x) + self.bias
        return activation(summation)

    def train(self, X, y):
        self.errors.clear()
        for epoch in range(self.epochs):
            total_error = 0
            for i in range(len(X)):
                prediction = self.predict(X[i])
                error = y[i] - prediction
                total_error += abs(error)
                self.weights += self.lr * error * X[i]
                self.bias += self.lr * error
            self.errors.append(total_error)

# --- Plot functions ---
def plot_decision_boundary(model, X, y, gate_name):
    x_min, x_max = -0.5, 1.5
    y_min, y_max = -0.5, 1.5
    h = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = np.array([model.predict(np.array([x, y])) for x, y in zip(xx.ravel(), yy.ravel())])
    Z = Z.reshape(xx.shape)

    plt.figure()
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Paired)
    plt.scatter(X[:,0], X[:,1], c=y, s=80, cmap=plt.cm.Paired, edgecolors='k')
    plt.title(f"{gate_name} Gate Decision Boundary")
    plt.xlabel("Input 1")
    plt.ylabel("Input 2")
    return plt.gcf()

def plot_errors(errors, gate_name):
    plt.figure()
    plt.plot(errors, marker='o')
    plt.title(f"{gate_name} Perceptron Training Error per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Total Error")
    return plt.gcf()

# --- Gate datasets ---
gates = {
    "AND": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0, 0, 0, 1])),
    "OR": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0, 1, 1, 1])),
    "AND-NOT": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0, 0, 1, 0])),
    "XOR": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0, 1, 1, 0])),
}
