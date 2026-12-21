"""Gate matrices.

Convention for multi-qubit gates: basis order |00>, |01>, |10>, |11>,
where the FIRST bit is the first qubit you pass in (e.g. the control of CNOT).

Rotations follow the same definition as Qiskit, R_P(theta) = exp(-i theta P / 2),
using the identity exp(-i a P) = cos(a) I - i sin(a) P, valid for any Pauli P
because P^2 = I.
"""
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)

# Phase gate S = diag(1, i).  S^2 = Z.
S = np.diag([1, 1j]).astype(complex)

# T gate = diag(1, e^{i pi/4}).  T^2 = S.
T = np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex)


def _pauli_rotation(P, theta):
    """exp(-i theta P / 2) = cos(theta/2) I - i sin(theta/2) P."""
    return np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * P


def rx(theta):
    """RX(theta) = exp(-i theta X / 2) = [[c, -is], [-is, c]]."""
    return _pauli_rotation(X, theta)


def ry(theta):
    """RY(theta) = exp(-i theta Y / 2) = [[c, -s], [s, c]]. All entries real."""
    return _pauli_rotation(Y, theta)


def rz(theta):
    """RZ(theta) = exp(-i theta Z / 2) = diag(e^{-i theta/2}, e^{i theta/2})."""
    return _pauli_rotation(Z, theta)


# Two-qubit gates, basis |00>, |01>, |10>, |11>.
# CNOT: flips the second bit when the first bit is 1  (|10> <-> |11>).
CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)

# CZ: puts a minus sign on |11> only. Symmetric in its two qubits.
CZ = np.diag([1, 1, 1, -1]).astype(complex)

# SWAP: exchanges the two qubits, so |01> <-> |10>.
SWAP = np.array([[1, 0, 0, 0],
                 [0, 0, 1, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1]], dtype=complex)

# Three-qubit gates (Week 4 extension), basis |000> ... |111>.
# CCZ: minus sign on |111> only.
CCZ = np.diag([1, 1, 1, 1, 1, 1, 1, -1]).astype(complex)

# Toffoli (CCX): flips the third bit when the first two are both 1.
CCX = np.eye(8, dtype=complex)
CCX[[6, 7]] = CCX[[7, 6]]


def mcz(k):
    """Multi-controlled Z on k qubits: minus sign on |11...1> only (2^k x 2^k)."""
    d = np.ones(2 ** k, dtype=complex)
    d[-1] = -1
    return np.diag(d)
