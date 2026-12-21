"""Cross-check against Qiskit on random circuits. Skipped if Qiskit isn't installed.

Qiskit labels basis states with qubit 0 as the RIGHTMOST bit ("little-endian");
qsim puts qubit 0 on the LEFT. reverse_qargs() converts Qiskit's vector to our order.
"""
import numpy as np
import pytest
from qsim import Circuit

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

ONE_Q = ["x", "y", "z", "h", "s", "t"]
ROT = ["rx", "ry", "rz"]
TWO_Q = ["cx", "cz", "swap"]


def random_pair(n, rng):
    ours, theirs = Circuit(n), QuantumCircuit(n)
    for _ in range(25):
        kind = rng.choice(["1q", "rot", "2q"] if n > 1 else ["1q", "rot"])
        if kind == "1q":
            g, q = rng.choice(ONE_Q), int(rng.integers(n))
            getattr(ours, g)(q); getattr(theirs, g)(q)
        elif kind == "rot":
            g, q, th = rng.choice(ROT), int(rng.integers(n)), float(rng.uniform(0, 2 * np.pi))
            getattr(ours, g)(th, q); getattr(theirs, g)(th, q)
        else:
            g = rng.choice(TWO_Q)
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            getattr(ours, g)(a, b); getattr(theirs, g)(a, b)
    return ours, theirs


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(10))
def test_random_circuits_match_qiskit(n, seed):
    rng = np.random.default_rng(1000 * n + seed)
    ours, theirs = random_pair(n, rng)
    expected = Statevector(theirs).reverse_qargs().data
    assert np.allclose(ours.run(), expected, atol=1e-10)


THREE_Q = ["ccx", "ccz"]


def random_pair_with_3q(n, rng, n_gates=40):
    ours, theirs = Circuit(n), QuantumCircuit(n)
    for _ in range(n_gates):
        kind = rng.choice(["1q", "rot", "2q", "3q"])
        if kind == "1q":
            g, q = rng.choice(ONE_Q), int(rng.integers(n))
            getattr(ours, g)(q); getattr(theirs, g)(q)
        elif kind == "rot":
            g, q, th = rng.choice(ROT), int(rng.integers(n)), float(rng.uniform(0, 2 * np.pi))
            getattr(ours, g)(th, q); getattr(theirs, g)(th, q)
        elif kind == "2q":
            g = rng.choice(TWO_Q)
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            getattr(ours, g)(a, b); getattr(theirs, g)(a, b)
        else:
            g = rng.choice(THREE_Q)
            a, b, c = (int(v) for v in rng.choice(n, size=3, replace=False))
            getattr(ours, g)(a, b, c); getattr(theirs, g)(a, b, c)
    return ours, theirs


@pytest.mark.parametrize("n", [3, 4, 6, 8, 10])
@pytest.mark.parametrize("seed", range(10))
def test_random_circuits_with_three_qubit_gates_match_qiskit(n, seed):
    rng = np.random.default_rng(5000 * n + seed)
    ours, theirs = random_pair_with_3q(n, rng)
    expected = Statevector(theirs).reverse_qargs().data
    assert np.allclose(ours.run(), expected, atol=1e-10)
