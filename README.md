# qsim: a quantum computer simulator from scratch

[![tests](https://github.com/shrihaaaan/qsim/actions/workflows/tests.yml/badge.svg)](https://github.com/shrihaaaan/qsim/actions/workflows/tests.yml)

A statevector quantum simulator written in plain NumPy, with gate-level noise
and an exact density-matrix mode, checked against IBM's Qiskit on over a thousand
randomly generated circuits.

**Author:** Shrihan Sahoo, B.Sc. (Research) Physics, Shiv Nadar University

![Noise vs depth](figures/noise_vs_depth.png)

## Why build this?

Quantum computing libraries hide the most important part: how a quantum state
actually changes when a gate acts on it. This project implements that from first
principles. It covers the state vector, gates as unitary matrices, measurement
by the Born rule, and noise as random Pauli errors. Every result is then checked
against Qiskit.

## Features

- [x] Gates: X, Y, Z, H, S, T, RX, RY, RZ, CNOT, CZ, SWAP, CCZ, Toffoli, multi-controlled Z, any custom unitary
- [x] Gate application by tensor contraction, for gates on any number of qubits. Memory grows as 2^n, not 4^n.
- [x] Measurement sampling (Born rule)
- [x] Noise: bit-flip, phase-flip and depolarizing channels, simulated with quantum trajectories
- [x] Exact density-matrix simulator, used to check the trajectory method
- [x] Cross-check: matches Qiskit to ~1e-15 on 1,080 random circuits with 1 to 14 qubits
- [x] Experiment: how noise destroys mirror circuits, compared with a (1 − p)^N model
- [x] Grover's search on 2 to 7 qubits, matching the textbook success probability
- [x] Benchmark: runs up to 26 qubits (1 GiB state) on a laptop-class machine

## Quick start

```bash
git clone https://github.com/shrihaaaan/qsim.git
cd qsim
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                       # 160 tests
```

```python
from qsim import Circuit, sample

bell = Circuit(2).h(0).cx(0, 1)
print(sample(bell.run(), 1000, rng=0))   # {'00': 473, '11': 527}
```

| Script | What it does |
|---|---|
| `examples/bell_ghz.py` | Bell and GHZ states |
| `examples/grover.py` | Grover's search, 2 to 7 qubits → `figures/grover.png` |
| `examples/noise_vs_depth.py` | Noise experiment on 3 and 4 qubits → `figures/noise_vs_depth.png` |
| `examples/validate_vs_qiskit.py` | Agreement with Qiskit on 1,080 random circuits |
| `examples/benchmark.py` | Time per gate vs qubit count → `figures/benchmark.png` |

## How it works

An n-qubit state is a vector of 2^n complex amplitudes. To apply a k-qubit gate,
qsim reshapes the vector into a tensor with n axes of size 2, contracts the gate's
input axes with the target qubits' axes (`np.tensordot`), and moves the output axes
back into place (`np.moveaxis`). This never builds the 2^n × 2^n matrix that the
textbook Kronecker-product method needs, and the same code works for 1-, 2- and
3-qubit gates without changes.

Noise is simulated with **quantum trajectories**: after every gate, each qubit it
touched suffers a random Pauli error (X, Y or Z) with some probability. Each run is
one possible history; averaging many runs gives the density matrix. qsim also has an
exact density-matrix mode, and the two agree to within sampling error (tested).

## Qubit-ordering convention (important)

qsim writes **qubit 0 as the leftmost bit**, as most textbooks do (Nielsen & Chuang).
On 3 qubits, `|001>` means qubit 2 is 1.

Qiskit uses the **opposite** order: qubit 0 is the rightmost bit. The cross-check
converts between the two with `Statevector.reverse_qargs()`. Mixing these up
is one of the most common bugs in quantum software.

## Results

### 1. Correctness
On 1,080 random circuits (60 gates each, mixing 1-, 2- and 3-qubit gates on 1 to 14
qubits), the largest difference between any qsim amplitude and Qiskit's was
**1.2 × 10⁻¹⁵**, which is floating-point round-off.

### 2. Noise destroys a computation, then saturates
Each mirror circuit runs a random circuit U and then U⁻¹, so without noise it always
returns to |0…0⟩. With depolarizing noise p = 0.01 per gate-qubit slot:

- The **error-free fraction** follows (1 − p)^N closely and crosses 1/e at
  N ≈ 1/p = 100, because (1 − p)^(1/p) → e⁻¹ for small p.
- The **return probability is always higher** than the error-free fraction. Not every
  error changes the answer: a Z error on a qubit in |0⟩ does nothing, two errors can
  cancel, and a scrambled state still lands on |0…0⟩ by chance.
- The return probability **levels off at 1/2ⁿ**: 0.125 for 3 qubits and 0.0625 for
  4 qubits. Enough random Pauli errors drive the state to the maximally mixed state
  I/2ⁿ, where every outcome is equally likely. Re-running with 4 qubits halved the
  plateau, as predicted.
- Trajectory results (600 shots) agree with the exact density-matrix calculation
  (lines in the plot) to within sampling error. Full numbers: `figures/noise_results.csv`.

### 3. Grover's search
| qubits | iterations | P(success), qsim | theory sin²((2k+1)θ) |
|---|---|---|---|
| 2 | 1 | 1.0000 | 1.0000 |
| 3 | 2 | 0.9453 | 0.9453 |
| 4 | 3 | 0.9613 | 0.9613 |
| 5 | 4 | 0.9992 | 0.9992 |
| 7 | 8 | 0.9956 | 0.9956 |

![Grover](figures/grover.png)

### 4. Performance
At 12 qubits, applying one gate by tensor contraction takes 0.03 ms, against 183 ms
for the full-matrix method (about 6,800× faster); the full matrix at 12 qubits already
needs 256 MiB. qsim ran a 26-qubit GHZ circuit (a 1 GiB state vector) in 37 s on a
2-core cloud machine. Each extra qubit doubles memory, so 16 GiB of RAM tops out near 29–30 qubits.

![Benchmark](figures/benchmark.png)

## Project layout

```
qsim/
  gates.py     gate matrices
  state.py     state vectors, apply_gate (tensor contraction), sampling
  circuit.py   Circuit class, inverse, composition
  noise.py     Pauli noise channels, quantum trajectories
  density.py   exact density-matrix simulation
  grover.py    Grover oracle, diffuser, optimal iteration count
tests/         160 tests: gates, state, noise, extensions, Qiskit cross-check
examples/      demos and experiments that produce the figures
figures/       generated plots and data
report/        project report (LaTeX + PDF)
docs/          explainer notes and original build plan
```

## What next

- 3-qubit bit-flip error-correction code on qsim, then scale up with Stim
- Amplitude-damping (T1) noise, which is not a Pauli channel
- Compare against noise data from IBM's public device calibrations

## References

- M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*, Ch. 2, 4, 6 and 8
- L. K. Grover, "A fast quantum mechanical algorithm for database search", STOC 1996
- Qiskit documentation: `qiskit.quantum_info.Statevector`

## License
MIT
