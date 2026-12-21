# qsim: explain it in an interview

Short answers to the questions a professor or interviewer is likely to ask.
Work through each one on paper until you can say it without notes.

## Gates

**Why must every gate be unitary?**
Probabilities are |amplitude|², and they must always add up to 1. A matrix U keeps
the length of every vector the same exactly when U†U = I. Unitarity also means every
gate can be undone (its inverse is U†), which is what `Circuit.inverse()` uses.

**Derive RX(θ).**
For any Pauli P, P² = I, so the power series of exp(−iaP) splits into even terms
(cos a · I) and odd terms (−i sin a · P). With a = θ/2:
RX(θ) = cos(θ/2) I − i sin(θ/2) X = [[c, −is], [−is, c]].

**Why is RX(π) = −iX and not X? Does the −i matter?**
Plug θ = π into the formula: cos(π/2) = 0, sin(π/2) = 1, so RX(π) = −iX. The −i
multiplies every amplitude by the same number (a global phase), so no measurement can
detect it. It *would* matter if the gate were controlled, because then the phase only
applies on part of the state.

**Why T² = S and S² = Z?**
They are diagonal, so squaring squares the phases: (e^{iπ/4})² = i, and i² = −1.

## The simulator core

**How does `apply_gate` work?**
Reshape the 2ⁿ vector into n axes of size 2, so each axis is one qubit. Reshape the
2ᵏ×2ᵏ gate into 2k axes (k output, k input). `np.tensordot` sums over the gate's input
axes and the chosen qubit axes. The new axes come out in front, so `np.moveaxis` puts
them back where the qubits were. Flatten.

**Why is that better than np.kron?**
The kron method builds I⊗…⊗U⊗…⊗I, a 2ⁿ×2ⁿ matrix: 4ⁿ entries. At 12 qubits that is
256 MiB for one gate; at 20 qubits it is 16 TiB. The tensor method only touches the 2ⁿ
amplitudes, doing 2ᵏ multiplications per amplitude. Measured: 0.03 ms vs 183 ms per gate
at 12 qubits.

**How many qubits fit in memory?**
Each amplitude is a complex128: 16 bytes. 2ⁿ × 16 bytes: 30 qubits = 16 GiB, so a 16 GB
laptop tops out around 28–29 qubits (tensordot needs a second copy). qsim ran 26 qubits
(1 GiB) in testing.

**Why does `apply_gate` already work for 3-qubit gates?**
Nothing in the contraction assumes k = 1 or 2: the reshape, tensordot and moveaxis all
take k as a parameter.

**What was the trickiest bug class?**
Qubit ordering. qsim puts qubit 0 on the left; Qiskit puts it on the right. A CNOT
with control 2 and target 0 is the test that catches a wrong `moveaxis`.

## Noise

**What is a quantum trajectory?**
One random run where errors are actually inserted. The real noisy state is a density
matrix ρ = average of |ψ⟩⟨ψ| over all possible error histories. Sampling histories and
averaging gives the same ρ with only 2ⁿ memory per run, instead of 4ⁿ for ρ itself.
qsim checks this against its exact density-matrix mode.

**Why does the error-free fraction cross 1/e at N = 1/p?**
P(no error in N slots) = (1 − p)^N ≈ e^{−pN}. At N = 1/p that is e⁻¹ ≈ 0.37.

**Why is the return probability higher than the error-free fraction?**
Some errors don't change the result: Z on a qubit in |0⟩ only adds a phase of +1; an X
error followed later by another X on the same qubit cancels; and even a fully scrambled
state still has a 1/2ⁿ chance of being measured as |0…0⟩.

**Why does the return probability level off at 1/2ⁿ?**
Many random Pauli errors drive any state toward the maximally mixed state I/2ⁿ, in which
all 2ⁿ outcomes are equally likely. 3 qubits → 1/8, 4 qubits → 1/16, both seen in the data.

## Grover

**How does it work?**
Start in the uniform superposition. The oracle flips the sign of the marked state; the
diffuser reflects every amplitude about the mean. Together they rotate the state by 2θ
toward the marked state, with sin θ = 1/√N. After k rounds, P = sin²((2k+1)θ). The best k
is about (π/4)√N. Do too many rounds and you rotate past it (see the oscillation plot).

**Why is n = 2 exact?**
N = 4 gives θ = 30°, so one round rotates to 3θ = 90°: exactly onto the marked state.

**How is the oracle built?**
X on every qubit that should be 0 turns the marked state into |11…1⟩; a multi-controlled
Z flips that sign; the X gates are undone.
