import streamlit as st
import numpy as np
from perceptron import Perceptron, plot_decision_boundary, plot_errors, gates

st.title("Logic Gate Perceptron Demonstration")

# User input
gate = st.selectbox("Choose gate", list(gates.keys()))
x1 = st.slider("Input 1", 0, 1)
x2 = st.slider("Input 2", 0, 1)

# Load dataset
X, y = gates[gate]

# Train perceptron
perceptron = Perceptron(n_inputs=2, lr=0.2, epochs=20)
perceptron.train(X, y)

# Predict single input
output = perceptron.predict(np.array([x1, x2]))
st.write(f"### Output for ({x1}, {x2}): {output}")

# Show truth table with predictions
st.subheader("Truth Table Predictions")
truth_table = []
for i, inp in enumerate(X):
    truth_table.append({"Input 1": inp[0], "Input 2": inp[1], "Expected": y[i], "Predicted": perceptron.predict(inp)})
st.table(truth_table)

# Show error plot
st.subheader("Training Error")
st.pyplot(plot_errors(perceptron.errors, gate))

# Show decision boundary
st.subheader("Decision Boundary")
st.pyplot(plot_decision_boundary(perceptron, X, y, gate))
