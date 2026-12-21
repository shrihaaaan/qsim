"""Noise by quantum trajectories.

Model: after every gate, each qubit the gate touched independently suffers a
Pauli error X with probability px, Y with probability py, Z with probability pz,
and nothing otherwise. A "channel" is the tuple (px, py, pz).

We run the circuit many times ("shots"), each time randomly inserting errors.
Each run is one possible history (a trajectory). Averaging |psi><psi| over
trajectories reproduces the density-matrix result (see qsim.density).
"""
import numpy as np
from . import gates as G
from .state import zero_state, apply_gate


def bit_flip(p):
    """X error with probability p."""
    return (p, 0.0, 0.0)


def phase_flip(p):
    """Z error with probability p."""
    return (0.0, 0.0, p)


def depolarizing(p):
    """With total probability p, apply X, Y or Z (each with probability p/3)."""
    return (p / 3, p / 3, p / 3)


def sample_pauli(channel, rng):
    """Draw one error from `channel`: G.X, G.Y, G.Z, or None for no error."""
    px, py, pz = channel
    r = rng.random()
    if r < px:
        return G.X
    if r < px + py:
        return G.Y
    if r < px + py + pz:
        return G.Z
    return None


def run_noisy(circuit, channel, shots, rng=None):
    """Run `circuit` `shots` times with Pauli noise after every gate.

    Returns a list of (final_state, n_errors) tuples, one per shot.
    """
    rng = np.random.default_rng(rng)
    n = circuit.n
    results = []
    for _ in range(shots):
        psi = zero_state(n)
        n_err = 0
        for _, U, qubits in circuit.ops:
            psi = apply_gate(psi, U, qubits, n)
            for q in qubits:
                E = sample_pauli(channel, rng)
                if E is not None:
                    psi = apply_gate(psi, E, (q,), n)
                    n_err += 1
        results.append((psi, n_err))
    return results
