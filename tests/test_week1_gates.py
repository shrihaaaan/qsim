"""Week 1: gate matrices. Run with:  pytest tests/test_week1_gates.py -v"""
import numpy as np
import pytest
from qsim import gates as G

FIXED = {"I": G.I, "X": G.X, "Y": G.Y, "Z": G.Z, "H": G.H, "S": G.S, "T": G.T,
         "CNOT": G.CNOT, "CZ": G.CZ, "SWAP": G.SWAP}


@pytest.mark.parametrize("name", FIXED)
def test_gate_is_unitary(name):
    U = FIXED[name]
    assert np.allclose(U.conj().T @ U, np.eye(len(U))), f"{name} is not unitary"


@pytest.mark.parametrize("theta", [0.0, 0.3, np.pi / 2, np.pi, 2.7])
@pytest.mark.parametrize("rot", ["rx", "ry", "rz"])
def test_rotations_are_unitary(rot, theta):
    U = getattr(G, rot)(theta)
    assert np.allclose(U.conj().T @ U, np.eye(2))


def test_s_squared_is_z():
    assert np.allclose(G.S @ G.S, G.Z)


def test_t_squared_is_s():
    assert np.allclose(G.T @ G.T, G.S)


def test_rotation_by_pi_is_pauli_up_to_phase():
    # RX(pi) = -i X, RY(pi) = -i Y, RZ(pi) = -i Z
    assert np.allclose(G.rx(np.pi), -1j * G.X)
    assert np.allclose(G.ry(np.pi), -1j * G.Y)
    assert np.allclose(G.rz(np.pi), -1j * G.Z)


def test_cnot_flips_target_only_when_control_is_1():
    # basis order |00>,|01>,|10>,|11>, first bit = control
    assert np.allclose(G.CNOT @ [0, 0, 1, 0], [0, 0, 0, 1])   # |10> -> |11>
    assert np.allclose(G.CNOT @ [0, 1, 0, 0], [0, 1, 0, 0])   # |01> -> |01>


def test_swap_exchanges_qubits():
    assert np.allclose(G.SWAP @ [0, 1, 0, 0], [0, 0, 1, 0])   # |01> -> |10>
