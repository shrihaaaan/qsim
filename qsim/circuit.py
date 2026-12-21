"""A minimal circuit container. Qubit 0 is the LEFTMOST bit in a basis label,
so on 3 qubits, X on qubit 2 takes |000> to |001> (index 1)."""
import numpy as np
from . import gates as G
from .state import zero_state, apply_gate


class Circuit:
    def __init__(self, n):
        self.n = n
        self.ops = []  # list of (name, matrix, qubits)

    def _add(self, name, U, *qubits):
        for q in qubits:
            if not 0 <= q < self.n:
                raise ValueError(f"qubit {q} out of range for {self.n} qubits")
        if len(set(qubits)) != len(qubits):
            raise ValueError("a gate cannot act on the same qubit twice")
        self.ops.append((name, U, tuple(qubits)))
        return self

    # single-qubit gates
    def x(self, q): return self._add("x", G.X, q)
    def y(self, q): return self._add("y", G.Y, q)
    def z(self, q): return self._add("z", G.Z, q)
    def h(self, q): return self._add("h", G.H, q)
    def s(self, q): return self._add("s", G.S, q)
    def t(self, q): return self._add("t", G.T, q)
    def rx(self, theta, q): return self._add("rx", G.rx(theta), q)
    def ry(self, theta, q): return self._add("ry", G.ry(theta), q)
    def rz(self, theta, q): return self._add("rz", G.rz(theta), q)
    # two-qubit gates
    def cx(self, control, target): return self._add("cx", G.CNOT, control, target)
    def cz(self, a, b): return self._add("cz", G.CZ, a, b)
    def swap(self, a, b): return self._add("swap", G.SWAP, a, b)
    # three-qubit and multi-qubit gates
    def ccz(self, a, b, c): return self._add("ccz", G.CCZ, a, b, c)
    def ccx(self, c1, c2, target): return self._add("ccx", G.CCX, c1, c2, target)
    def mcz(self, *qubits): return self._add("mcz", G.mcz(len(qubits)), *qubits)
    def unitary(self, U, *qubits, name="u"):
        """Append an arbitrary k-qubit unitary acting on `qubits`."""
        U = np.asarray(U, dtype=complex)
        if not np.allclose(U.conj().T @ U, np.eye(len(U)), atol=1e-10):
            raise ValueError("matrix is not unitary")
        return self._add(name, U, *qubits)

    def inverse(self):
        """The circuit run backwards with every gate replaced by its adjoint."""
        inv = Circuit(self.n)
        for name, U, qs in reversed(self.ops):
            inv.ops.append((name + "_dg", U.conj().T, qs))
        return inv

    def __add__(self, other):
        if other.n != self.n:
            raise ValueError("circuits must have the same number of qubits")
        out = Circuit(self.n)
        out.ops = self.ops + other.ops
        return out

    def __len__(self):
        return len(self.ops)

    def run(self, initial=None):
        psi = zero_state(self.n) if initial is None else initial.copy()
        for _, U, qs in self.ops:
            psi = apply_gate(psi, U, qs, self.n)
        return psi
