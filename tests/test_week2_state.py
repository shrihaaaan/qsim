"""Week 2: applying gates to states. Run with:  pytest tests/test_week2_state.py -v

Convention: qubit 0 is the LEFTMOST bit. On 3 qubits, |001> means qubit 2 is 1.
"""
import numpy as np
from qsim import Circuit, zero_state, apply_gate, gates as G


def basis(label):
    v = np.zeros(2 ** len(label), dtype=complex); v[int(label, 2)] = 1; return v


def test_zero_state():
    assert np.allclose(zero_state(3), basis("000"))


def test_x_on_each_qubit():
    assert np.allclose(apply_gate(zero_state(3), G.X, (0,), 3), basis("100"))
    assert np.allclose(apply_gate(zero_state(3), G.X, (1,), 3), basis("010"))
    assert np.allclose(apply_gate(zero_state(3), G.X, (2,), 3), basis("001"))


def test_hadamard_superposition():
    psi = Circuit(1).h(0).run()
    assert np.allclose(psi, np.array([1, 1]) / np.sqrt(2))


def test_bell_state():
    psi = Circuit(2).h(0).cx(0, 1).run()
    assert np.allclose(psi, (basis("00") + basis("11")) / np.sqrt(2))


def test_cnot_respects_qubit_order():
    # control = qubit 2, target = qubit 0: |001> -> |101>
    psi = apply_gate(basis("001"), G.CNOT, (2, 0), 3)
    assert np.allclose(psi, basis("101"))


def test_non_adjacent_cnot():
    psi = Circuit(3).x(0).cx(0, 2).run()
    assert np.allclose(psi, basis("101"))


def test_ghz_state():
    c = Circuit(4).h(0)
    for q in range(3):
        c.cx(q, q + 1)
    assert np.allclose(c.run(), (basis("0000") + basis("1111")) / np.sqrt(2))


def test_norm_is_preserved():
    rng = np.random.default_rng(0)
    c = Circuit(5)
    for _ in range(50):
        c.ry(rng.uniform(0, 6.28), int(rng.integers(5)))
        a, b = rng.choice(5, size=2, replace=False)
        c.cx(int(a), int(b))
    assert np.isclose(np.linalg.norm(c.run()), 1.0)


def test_circuit_then_inverse_returns_to_start():
    rng = np.random.default_rng(1)
    c = Circuit(4)
    for _ in range(30):
        c.rx(rng.uniform(0, 6.28), int(rng.integers(4))).t(int(rng.integers(4)))
        a, b = rng.choice(4, size=2, replace=False)
        c.cz(int(a), int(b))
    assert np.allclose((c + c.inverse()).run(), zero_state(4))
