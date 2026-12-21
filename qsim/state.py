"""State vectors: the heart of the simulator.

Convention: qubit 0 is the LEFTMOST bit of a basis label. On 3 qubits,
|001> (index 1) means qubit 2 is 1 and qubits 0 and 1 are 0.
"""
import numpy as np


def zero_state(n):
    """|00...0> on n qubits, as a complex vector of length 2**n."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    return psi


def apply_gate(state, gate, qubits, n):
    """Apply a k-qubit gate to `qubits` of an n-qubit state, for any k <= n.

    state  : complex vector of length 2**n
    gate   : (2**k x 2**k) unitary matrix
    qubits : tuple of k qubit indices, e.g. (0,) or (2, 0). Order matters:
             for CNOT, qubits[0] is the control.
    returns: the new state vector (length 2**n)

    Method (tensor contraction, never builds a 2**n x 2**n matrix):
      1. View the state as a tensor with n axes of size 2, so
         psi[b0, ..., b(n-1)] is the amplitude of |b0 ... b(n-1)>.
      2. View the gate as a tensor with 2k axes: k output axes, then k input axes.
      3. Contract the gate's input axes with the state's axes listed in `qubits`.
      4. tensordot puts the k new (output) axes at the front; move them back
         to the positions in `qubits`.
      5. Flatten back to a vector.

    Cost: O(2**n * 2**k) time and O(2**n) memory, versus O(4**n) memory for
    the Kronecker-product method.
    """
    qubits = tuple(int(q) for q in qubits)
    k = len(qubits)
    if gate.shape != (2 ** k, 2 ** k):
        raise ValueError(f"gate of shape {gate.shape} does not act on {k} qubit(s)")
    psi = np.asarray(state).reshape((2,) * n)
    U = np.asarray(gate).reshape((2,) * (2 * k))
    out = np.tensordot(U, psi, axes=(list(range(k, 2 * k)), list(qubits)))
    out = np.moveaxis(out, list(range(k)), list(qubits))
    return out.reshape(2 ** n)


def probabilities(state):
    """Born rule: probability of each basis state is |amplitude|^2."""
    return np.abs(state) ** 2


def sample(state, shots, rng=None):
    """Simulate measuring every qubit `shots` times. Returns counts like {'00': 497, '11': 503}."""
    rng = np.random.default_rng(rng)
    n = int(np.log2(len(state)))
    p = probabilities(state)
    p = p / p.sum()
    outcomes = rng.choice(len(state), size=shots, p=p)
    counts = {}
    for o in outcomes:
        key = format(o, f"0{n}b")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
