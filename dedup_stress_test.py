"""Dedup stress test: which circuits does the fingerprint call duplicates?

Builds variants of the Seeds seed circuit and compares each variant's
fingerprint to the seed's. No training happens: the fingerprint only runs
24 training rows at two fixed parameter draws.

Usage: python dedup_stress_test.py path/to/sota/QuantumVQC
"""
import sys
import importlib

import numpy as np

sys.path.insert(0, sys.argv[1])
network = importlib.import_module("network")

ORIGINAL = {name: getattr(network, name) for name in
            ("feature_map", "n_layer_params", "variational_layer", "entangle",
             "N_LAYERS", "readout", "train")}


def reset():
    for name, value in ORIGINAL.items():
        setattr(network, name, value)


def fingerprint_and_size():
    model = network.build_circuit(network.N_QUBITS)
    fp = network.fingerprint(model, DATA)
    metrics = network.circuit_metrics(model)
    return fp, metrics["gate_count"], len(model[2])


# ---------- variants ----------

def exact_copy():
    pass


def extra_cancelling_gates():
    # H then H on one qubit does nothing, but adds 2 gates
    def entangle(qc):
        ORIGINAL["entangle"](qc)
        qc.h(3)
        qc.h(3)
    network.entangle = entangle


def swapped_parameter_order():
    # same circuit, RY and RZ angles just stored in the other order
    def variational_layer(qc, params):
        for i in range(qc.num_qubits):
            qc.ry(params[2 * i + 1], i)
            qc.rz(params[2 * i], i)
    network.variational_layer = variational_layer


def train_with_comment():
    def make():
        def train(cost_fn, n_params, rng, max_passes):
            # random start, then COBYLA
            theta0 = rng.uniform(0, 2 * np.pi, n_params)
            res = minimize(cost_fn, theta0, method="COBYLA", options={"maxiter": max_passes})
            return res.x
        return train
    network.train = make()


def train_renamed_variable():
    def make():
        def train(cost_fn, n_params, rng, max_passes):
            start = rng.uniform(0, 2 * np.pi, n_params)
            res = minimize(cost_fn, start, method="COBYLA", options={"maxiter": max_passes})
            return res.x
        return train
    network.train = make()


def tiny_extra_rotation():
    # RZ(1e-6): basically nothing
    def entangle(qc):
        ORIGINAL["entangle"](qc)
        qc.rz(1e-6, 0)
    network.entangle = entangle


def reversed_cnot_ring():
    # genuinely different entanglement
    def entangle(qc):
        n = qc.num_qubits
        for i in range(n):
            qc.cx((i + 1) % n, i)
    network.entangle = entangle


def three_layers():
    # genuinely different depth
    network.N_LAYERS = 3


VARIANTS = [
    ("exact copy", exact_copy, "duplicate"),
    ("seed + H H per layer (does nothing)", extra_cancelling_gates, "duplicate"),
    ("seed + RZ(1e-6)", tiny_extra_rotation, "duplicate"),
    ("RY/RZ angle order swapped", swapped_parameter_order, "duplicate"),
    ("train(): added a comment", train_with_comment, "duplicate"),
    ("train(): renamed a variable", train_renamed_variable, "duplicate"),
    ("CNOT ring reversed", reversed_cnot_ring, "different"),
    ("3 layers instead of 2", three_layers, "different"),
]

if __name__ == "__main__":
    from scipy.optimize import minimize  # used by the train() variants
    DATA = network.load_data()

    reset()
    seed_fp, seed_gates, seed_params = fingerprint_and_size()
    print(f"seed: {seed_gates} gates, {seed_params} trainable angles\n")

    rows = []
    for name, apply, should_be in VARIANTS:
        reset()
        apply()
        fp, gates, params = fingerprint_and_size()
        caught = "duplicate" if fp == seed_fp else "different"
        verdict = "OK" if caught == should_be else "WRONG"
        rows.append((name, gates, params, should_be, caught, verdict))

    print(f"{'variant':38s} {'gates':>5s} {'angles':>6s}  {'should be':10s} {'dedup says':10s} result")
    for name, gates, params, should_be, caught, verdict in rows:
        print(f"{name:38s} {gates:5d} {params:6d}  {should_be:10s} {caught:10s} {verdict}")
