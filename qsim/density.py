"""Density-matrix simulation (extension).

Instead of sampling random error trajectories, evolve the full density matrix
rho (2**n x 2**n) exactly. A Pauli channel on qubit q is
    rho -> (1 - px - py - pz) rho + px X rho X + py Y rho Y + pz Z rho Z.

This is the exact average of the trajectory method in qsim.noise, so the two
must agree up to sampling error. It costs 4**n memory instead of 2**n.
"""
import numpy as np
from . import gates as G
from .state import apply_gate


def zero_density(n):
    rho = np.zeros((2 ** n, 2 ** n), dtype=complex)
    rho[0, 0] = 1.0
    return rho


def apply_gate_dm(rho, gate, qubits, n):
    """rho -> U rho U^dagger, using the statevector routine on rows and columns.

    Treat rho as a 2n-qubit tensor: U acts on the "ket" axes, and U* acts on
    the "bra" axes (shifted by n).
    """
    qubits = tuple(qubits)
    vec = rho.reshape(4 ** n)
    vec = apply_gate(vec, gate, qubits, 2 * n)
    vec = apply_gate(vec, gate.conj(), tuple(q + n for q in qubits), 2 * n)
    return vec.reshape(2 ** n, 2 ** n)


def apply_pauli_channel(rho, channel, q, n):
    px, py, pz = channel
    out = (1 - px - py - pz) * rho
    for p, P in ((px, G.X), (py, G.Y), (pz, G.Z)):
        if p:
            out = out + p * apply_gate_dm(rho, P, (q,), n)
    return out


def run_density(circuit, channel=(0.0, 0.0, 0.0)):
    """Exact noisy evolution, same noise model as qsim.noise.run_noisy."""
    n = circuit.n
    rho = zero_density(n)
    for _, U, qubits in circuit.ops:
        rho = apply_gate_dm(rho, U, qubits, n)
        for q in qubits:
            rho = apply_pauli_channel(rho, channel, q, n)
    return rho
