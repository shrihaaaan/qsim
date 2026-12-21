"""Grover's search, built only from gates the Circuit class already has.

On n qubits, Grover finds the one marked basis state among N = 2**n in about
(pi/4) sqrt(N) oracle calls. After k iterations the success probability is
sin^2((2k + 1) theta) with sin(theta) = 1 / sqrt(N).
"""
import numpy as np
from .circuit import Circuit


def optimal_iterations(n):
    """Number of Grover iterations that maximises the success probability."""
    theta = np.arcsin(1 / np.sqrt(2 ** n))
    return max(1, int(np.floor(np.pi / (4 * theta))))


def _phase_flip_all_ones(c, qubits):
    """Minus sign on |11...1> of `qubits` (Z, CZ, CCZ or a general MCZ)."""
    if len(qubits) == 1:
        c.z(qubits[0])
    elif len(qubits) == 2:
        c.cz(*qubits)
    elif len(qubits) == 3:
        c.ccz(*qubits)
    else:
        c.mcz(*qubits)


def add_oracle(c, marked):
    """Flip the sign of basis state `marked` only.

    Wrap a multi-controlled Z in X gates on every qubit that should be 0,
    so the marked state is mapped to |11...1>, flipped, and mapped back.
    """
    qs = list(range(c.n))
    zeros = [q for q, b in enumerate(marked) if b == "0"]
    for q in zeros:
        c.x(q)
    _phase_flip_all_ones(c, qs)
    for q in zeros:
        c.x(q)
    return c


def add_diffuser(c):
    """Inversion about the mean: H X (MCZ) X H on every qubit.

    This equals -(2|s><s| - I); the overall minus sign is a global phase.
    """
    qs = list(range(c.n))
    for q in qs:
        c.h(q)
    for q in qs:
        c.x(q)
    _phase_flip_all_ones(c, qs)
    for q in qs:
        c.x(q)
    for q in qs:
        c.h(q)
    return c


def grover_circuit(marked, iterations=None):
    n = len(marked)
    if iterations is None:
        iterations = optimal_iterations(n)
    c = Circuit(n)
    for q in range(n):
        c.h(q)
    for _ in range(iterations):
        add_oracle(c, marked)
        add_diffuser(c)
    return c
