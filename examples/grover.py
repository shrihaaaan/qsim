"""WEEK 4: Grover's search on your own simulator.   python examples/grover.py

Goal: on n qubits, find the one "marked" basis state among 2**n in about
(pi/4) * sqrt(2**n) steps instead of ~2**n / 2 guesses.

You need three pieces, all built from gates your Circuit already has:
  1. Start: H on every qubit (uniform superposition).
  2. Oracle: flip the sign of the marked state only.
     For n = 2 and marked = '11', that's just a CZ.
     For other marked states, wrap the CZ in X gates on the qubits that
     should be 0.
  3. Diffuser ("inversion about the mean"):
     H on all, X on all, CZ, X on all, H on all.

Start with n = 2 (one iteration finds the answer with probability 1).
Extension: n = 3 needs a CCZ gate. Add a 3-qubit gate (8x8 diagonal matrix)
and check that your apply_gate already handles k = 3. (Does it? Why?)
"""
import numpy as np
from qsim import Circuit, sample

MARKED = "11"
n = len(MARKED)

c = Circuit(n)
# TODO 1: uniform superposition
# TODO 2: oracle for MARKED
# TODO 3: diffuser

counts = sample(c.run(), 1000, rng=0)
print("counts:", counts)
print("found:", max(counts, key=counts.get), "| expected:", MARKED)
