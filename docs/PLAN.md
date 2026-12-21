# 4-week plan

Budget about 1–1.5 hours a day, 5 days a week. Each week ends when its tests pass.
Don't look up a finished simulator's code. Getting stuck and working it out
yourself is what makes this project yours.

---

## Week 0: today (30 minutes)

1. Install: `pip install -e ".[dev]"`
2. Run `pytest`. Almost everything fails. That's expected: the failures are your to-do list.
3. Create a GitHub repo called `qsim` at github.com/shrihaaaan and push this folder:
   ```bash
   git init && git add . && git commit -m "Project skeleton"
   git branch -M main
   git remote add origin https://github.com/shrihaaaan/qsim.git
   git push -u origin main
   ```
4. Commit after every small win from now on. A history of steady commits shows
   professors that you really built this.

---

## Week 1: gates (`qsim/gates.py`)

**Learn:** unitary matrices, the Pauli matrices, rotations exp(−iθP/2), tensor (Kronecker) products.
Read Nielsen & Chuang §1.3 and §4.2.

- Day 1: fill in S and T. Check by hand that T² = S.
- Day 2: derive RX, RY and RZ from exp(−iaP) = cos(a)·I − i·sin(a)·P. Write the derivation on paper first.
- Day 3: CNOT, CZ, SWAP. For each, write out what it does to |00>, |01>, |10>, |11>, then build the matrix.
- Day 4–5: `pytest tests/test_week1_gates.py -v` until it's all green. Commit.

**Be able to explain:** why every gate must be unitary; why RX(π) = −iX instead of X, and why the −i doesn't matter.

---

## Week 2: the simulator core (`qsim/state.py`)

**Learn:** the n-qubit state space, tensor products of states, NumPy reshape, tensordot and moveaxis.

- Day 1: `probabilities()` (one line). Then do the **warm-up**: in a scratch file, apply H to
  qubit 1 of 3 using `np.kron(np.kron(I, H), I)`. Check it by hand.
- Day 2–3: write `apply_gate` the fast way (follow the 5 steps in its docstring).
  Test on tiny cases in a Python shell before running pytest.
- Day 4: `pytest tests/test_week2_state.py -v`. The tricky test is
  `test_cnot_respects_qubit_order` (control *after* target). If it fails, check your `moveaxis`.
- Day 5: `pytest tests/test_vs_qiskit.py -v`, 50 random circuits against Qiskit.
  When these pass, your simulator is correct. Run `python examples/bell_ghz.py`. Commit.

**Be able to explain:** why the kron method needs a 2ⁿ×2ⁿ matrix and yours doesn't;
roughly how many qubits fit in your laptop's memory (each amplitude is 16 bytes).

---

## Week 3: noise (`qsim/noise.py`), the research part

**Learn:** Pauli errors, bit-flip, phase-flip and depolarizing channels, Monte Carlo sampling.
Read Nielsen & Chuang §8.3.

- Day 1: the three channel functions and `sample_pauli`.
- Day 2: `run_noisy`. Then `pytest tests/test_week3_noise.py -v`.
- Day 3: run `python examples/noise_vs_depth.py`. Move the plot into `figures/`.
- Day 4–5: **explain your plot** in the README (3 to 5 sentences). Questions to answer:
  1. Where does the error-free fraction cross 1/e, and why there? (This tests your LinkedIn post.)
  2. Why is the return probability *higher* than the error-free fraction?
     (Try a Z error on a qubit that's in |0>.)
  3. The return probability stops falling and levels off. At what value, and why?
     (Hint: what does a completely scrambled 3-qubit state look like?)
  4. Re-run with 4 qubits. Does the level change the way you predicted?

This week is what turns a coding exercise into physics.

---

## Week 4: Grover and shipping

- Day 1–2: finish `examples/grover.py` for n = 2. It should find the marked state 100% of the time.
- Day 3: extension: add a CCZ gate and run Grover on 3 qubits. Does your `apply_gate`
  already work for 3-qubit gates? Why?
- Day 4: tick off the README checklist and add the plot and results paragraph.
- Day 5: write a 2–3 page LaTeX report (method, validation, noise result, what you'd do next).

**Then:**
- Add the project to your CV (the line is already in your .tex, commented out).
  Fill in the real numbers: max qubits tested, max error against Qiskit.
- Post on LinkedIn: one post about what broke and how you fixed it,
  and one with the noise plot and your answer to question 2 above.

---

## Extensions (only after Week 4)

- Density-matrix simulator: compare it with your trajectory results. They should agree.
- Benchmark: run time against qubit count, up to your laptop's limit. Plot it on a log scale.
- Use qsim for the error-correction project (3-qubit bit-flip code), which leads into the Stim project.
