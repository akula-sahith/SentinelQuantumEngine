from flask import Flask, request, jsonify
import pennylane as qml
from pennylane import numpy as np
from collections import Counter
from flask_cors import CORS

qml.capture.disable()


app = Flask(__name__)
CORS(app)

# -----------------------------
# QUBO COST FUNCTION (CLASSICAL)
# -----------------------------
def qubo_cost(bitstring, Q):
    cost = 0
    n = len(bitstring)
    for i in range(n):
        for j in range(n):
            cost += Q[i][j] * bitstring[i] * bitstring[j]
    return cost


# -----------------------------
# BUILD QAOA CIRCUIT
# -----------------------------
def build_qaoa_circuit(Q, p=1):
    n = len(Q)
    dev = qml.device("default.qubit", wires=n, shots=1000)

    @qml.qnode(dev)
    def circuit(params):
        gammas = params[:p]
        betas = params[p:]

        # Initial superposition
        for i in range(n):
            qml.Hadamard(wires=i)

        # QAOA layers
        for layer in range(p):

            # Cost Hamiltonian
            for i in range(n):
                if Q[i][i] != 0:
                    qml.RZ(2 * gammas[layer] * Q[i][i], wires=i)

            for i in range(n):
                for j in range(i + 1, n):
                    if Q[i][j] != 0:
                        qml.CNOT(wires=[i, j])
                        qml.RZ(2 * gammas[layer] * Q[i][j], wires=j)
                        qml.CNOT(wires=[i, j])

            # Mixer Hamiltonian
            for i in range(n):
                qml.RX(2 * betas[layer], wires=i)

        return qml.sample(wires=range(n))

    return circuit


# -----------------------------
# OPTIMIZATION LOOP
# -----------------------------
def optimize_qaoa(Q, p=1, steps=40):
    n = len(Q)

    circuit = build_qaoa_circuit(Q, p)

    # Initialize parameters
    params = np.random.uniform(0, np.pi, 2 * p, requires_grad=True)

    opt = qml.GradientDescentOptimizer(stepsize=0.2)

    best_solution = None
    best_cost = float("inf")

    for step in range(steps):

        samples = circuit(params)

        # Convert samples to bitstrings
        bitstrings = ["".join(map(str, s)) for s in samples]

        # Count frequency
        counts = Counter(bitstrings)
        most_common = counts.most_common(1)[0][0]

        bit_arr = [int(b) for b in most_common]
        cost = qubo_cost(bit_arr, Q)

        # Track best
        if cost < best_cost:
            best_cost = cost
            best_solution = bit_arr

        # Dummy gradient step (stochastic update)
        params = params - 0.1 * np.random.uniform(-1, 1, size=len(params))

    return best_solution, best_cost


# -----------------------------
# API ENDPOINT
# -----------------------------
@app.route("/optimize", methods=["POST"])
def optimize():
    try:
        data = request.json

        if "qubo" not in data:
            return jsonify({"error": "No qubo matrix provided"}), 400

        Q = data["qubo"]

        if len(Q) == 0:
            return jsonify({"solution": [], "cost": 0})

        # Convert to float
        Q = [[float(x) for x in row] for row in Q]

        solution, cost = optimize_qaoa(Q, p=2, steps=50)

        return jsonify({
            "solution": solution,
            "cost": cost
        })

    except Exception as e:
        print("Error:", e)
        return jsonify({"error": str(e)}), 500


# -----------------------------
# RUN SERVER (NO DOUBLE EXECUTION)
# -----------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)