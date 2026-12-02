# S1 anchor eval (2026-12-02, constructor anthropic/claude-opus-5-5)

| subfield | request | outcome | anchor | title | attempts | turns | rejected | cost |
|---|---|---|---|---|---|---|---|---|
| quant-ph | s1eval-20261202T052246-quant-ph-1 | anchor | 2412.03354v3 | Exact steady state of quantum van der Pol oscillator: critical phenome | 2/20 | 10 | 0 | $0.27 |
| quant-ph | s1eval-20261202T052246-quant-ph-2 | anchor | 2305.03436v1 | Invasiveness of non-equilibrium quantum thermometry | 2/20 | 7 | 0 | $0.15 |
| quant-ph | s1eval-20261202T052246-quant-ph-3 | anchor | 2011.02148v1 | Hidden time-reversal symmetry, quantum detailed balance and exact solu | 3/20 | 11 | 0 | $0.35 |
| stat-mech | s1eval-20261202T052246-stat-mech-1 | anchor | 2304.09348v2 | The cost of stochastic resetting | 3/20 | 9 | 0 | $0.21 |
| stat-mech | s1eval-20261202T052246-stat-mech-2 | anchor | 2502.03225v1 | Nested Stochastic Resetting: Nonequilibrium Steady-states and Exact Co | 2/20 | 7 | 0 | $0.17 |
| stat-mech | s1eval-20261202T052246-stat-mech-3 | anchor | 2307.06770v2 | Current fluctuations in a partially asymmetric simple exclusion proces | 2/20 | 9 | 0 | $0.26 |

- found an anchor passing all checks for < $2: 6/6
- distinct anchors: 6/6
- total cost: $1.40

## s1eval-20261202T052246-quant-ph-1: 2412.03354v3 — Exact steady state of quantum van der Pol oscillator: critical phenomena and enhanced metrology

- subfield_fit: PASS (code+llm) — code: primary category quant-ph is a target category; judgment: Open quantum system (Lindblad master equation for a nonlinear cavity mode), dissipative phase transition and steady-state quantum metrology/QFI — core quant-ph.
- parseable_format: PASS (code) — LaTeX source parsed: 96 numbered equations, 4 sections
- substance: PASS (code+llm) — code: 96 numbered equations (>= 10), 17 pages; judgment: Own analytic derivation: complex-P solution of the Fokker-Planck equation, exact steady-state photon distribution, asymptotic limits of moments and QFI with appendices A-C.
- veracity: PASS (code+llm) — code: published: doi:10.1103/zybb-vxfz; judgment: Published in Phys. Rev. A (DOI 10.1103/zybb-vxfz); I verified Eq. (8) against a direct Fock-space numerical steady state to machine precision and Eq. (16) converges numerically.
- novelty: PASS (code+llm) — code: not in lineage memory (base id, SHA-256 and source URL all new); judgment: No prior scenarios in lineage memory; paper not previously used.
- solvability: PASS (code+llm) — code: cited result exists: Eq. (16); judgment: Closed-form thermodynamic-limit QFI/SNR of the steady state, verified numerically in sandbox from the Fock-space rate equation; modifications (e.g. adding thermal noise, other nonlinear loss order) are tractable.
- target: Thermodynamic-limit (eta->0) signal-to-noise ratio / QFI for estimating pump rate g from the steady state, in the three regimes: kappa/(g(kappa-g)^2) for g<kappa, (pi-2)/(2 pi eta kappa) at g=kappa, 1/(2 eta (g-kappa)) for g>kappa ({'equation_label': 'eq:lims', 'equation_number': '16', 'note': 'built from exact steady state Eq. (8) and limits Eqs. (14)-(15)'})
- sketch: Steady state is diagonal; write rate equations for p_n with transitions n->n+1 at g(n+1), n->n-1 at kappa n, n->n-2 at eta n(n-1). Exact p_n via Eq. (8) hypergeometric form; compute N_a, Var(N), dN/dg, Fisher information sum (dp_n)^2/p_n. Asymptotics: at g=kappa, scaling n ~ sqrt(kappa/eta) gives a half-Gaussian distribution p(n) ∝ exp(-eta n^2/kappa) yielding the (pi-2)/(2pi) factors; verify numerically with mpmath/scipy for small eta (done: eta*F -> 0.188 at eta=1e-3 approaching 0.1817 with O(sqrt(eta)) corrections).
- why: Published PRA paper (quant-ph primary) giving the exact steady state of the quantum van der Pol oscillator (diagonal, hypergeometric photon distribution, Eq. 8) and closed-form eta->0 limits of photon-number moments and steady-state QFI/SNR for pump-rate estimation (Eqs. 9, 14-16). Eq. 8 verified to machine precision against direct Fock-space steady state; Eq. 16 critical-point value (pi-2)/(2 pi eta kappa) confirmed numerically to converge. Clean basis for modified-result (e.g., thermal bath, different nonlinear loss) or omitted-step challenges with exact answers.

## s1eval-20261202T052246-quant-ph-2: 2305.03436v1 — Invasiveness of non-equilibrium quantum thermometry

- subfield_fit: PASS (code+llm) — code: primary category quant-ph is a target category; judgment: Open quantum system (pure-dephasing spin-boson) used for quantum thermometry/metrology with QFI — core quant-ph.
- parseable_format: PASS (code) — LaTeX source parsed: 45 numbered equations, 15 sections
- substance: PASS (code+llm) — code: 45 numbered equations (>= 10), 9 pages; judgment: Derives global unitary, reduced dephasing function, absorbed heat formula and closed forms for several cutoffs, QFI and short-time expansions.
- veracity: PASS (code+llm) — code: published: Phys. Rev. A 108, 062421 (2023); judgment: Published in Phys. Rev. A 108, 062421; established authors (Albarelli, Paris, Vacchini, Smirne); closed forms verified numerically in sandbox.
- novelty: PASS (code+llm) — code: not in lineage memory (base id, SHA-256 and source URL all new); judgment: Lineage memory has no recent scenarios; paper not previously used.
- solvability: PASS (code+llm) — code: cited result exists: Eq. (S21) in Sec. A 2 2; judgment: Absorbed heat for Gaussian cutoff is a closed form obtainable from Eq. (2) by a standard integral; verified against numerical quadrature.
- target: Closed-form absorbed heat Q^Gauss(t) = λ² ω_c Γ(s/2)[1 − 1F1(s/2;1/2;−t²ω_c²/4)] for a pure-dephasing qubit with Ohmic-like spectral density and Gaussian cutoff ({'section': 'A 2 2', 'equation_number': 'S21'})
- sketch: Start from Q(t)=2λ²∫J(ω)(1−cos ωt)/ω dω (Eq. 2 with A_S=λσ_z), insert J=ω(ω/ω_c)^{s-1}e^{-ω²/ω_c²}, substitute x=ω/ω_c, use ∫x^{s-1}e^{-x²}dx=Γ(s/2)/2 and ∫x^{s-1}e^{-x²}cos(xτ)dx=Γ(s/2)/2·1F1(s/2;1/2;−τ²/4). Verify with mpmath quadrature (done: agree to 15 digits at s=2.3, τ=1.7).
- why: Published PRA paper (Albarelli et al.) on pure-dephasing spin-boson quantum thermometry with closed-form dephasing functions, QFI and absorbed heat for exponential/Gaussian/hard cutoffs (Eqs. 1-3, S16-S24); target Eq. S21 verified numerically. Rich ground for modified-result (other cutoffs, qudit probes, coupling operators) and omitted-step challenges.

## s1eval-20261202T052246-quant-ph-3: 2011.02148v1 — Hidden time-reversal symmetry, quantum detailed balance and exact solutions of driven-dissipative quantum systems

- subfield_fit: PASS (code+llm) — code: primary category quant-ph is a target category; judgment: Open quantum systems / Lindblad driven-dissipative qubits and cavities, quantum detailed balance — core quant-ph quantum optics.
- parseable_format: PASS (code) — LaTeX source parsed: 216 numbered equations, 48 sections
- substance: PASS (code+llm) — code: 216 numbered equations (>= 10), 20 pages; judgment: Original theory paper with explicit analytic derivations (TFD correlators, Liouvillian eigensystems, closed-form time asymmetries, CQA steady states).
- veracity: PASS (code+llm) — code: published: PRX Quantum 2, 020336 (2021); judgment: Published in PRX Quantum 2, 020336 (2021) by Clerk group; I numerically reproduced Eqs. (32),(33),(71),(73) exactly.
- novelty: PASS (code+llm) — code: not in lineage memory (base id, SHA-256 and source URL all new); judgment: Not in lineage memory; no prior scenarios recorded, so a hidden-TRS TFD correlator challenge for driven qubit is not a repeat.
- solvability: PASS (code+llm) — code: cited result exists: Eq. (71) in Sec. VII A 2; judgment: Closed-form time asymmetry of the classical TFD correlator for thermal Rabi-driven qubit is fully specified by Eqs. (16),(19)-(21),(31),(64) and reproducible with a 4x4 Liouvillian; verified numerically in sandbox.
- target: Closed-form time asymmetry C^cl_yz(t)-C^cl_yz(-t) of the classical part of the TFD sigma_y-sigma_z correlator for a resonantly Rabi-driven qubit with thermal dissipation (reduces to Eq. 32 at n_th=0), together with entanglement correction Eq. 73 and the no-hidden-TRS condition Eq. 74. ({'section': 'VII A 2', 'equation_number': '71'})
- sketch: Build the Lindblad Liouvillian for H=(Omega/2)sigma_x, c1=sqrt(kappa(1+n))sigma_-, c2=sqrt(kappa n)sigma_+; get steady state analytically/numerically, diagonalize it, construct T=(1-2ib' sigma_x)/sqrt(4b'^2+1) K_z (Eq. 31 with psi), evaluate Heisenberg-picture sigma_y(t), sigma_z(t) via adjoint Liouvillian exponential, and form Eqs. (20)-(21) for t and -t. Symbolic version via sympy on the 4x4 Liouvillian (eigenvalues -kappa', -3kappa'/4 ± i alpha kappa'/4). Verified numerically: matches Eqs. 32,33,71,73.
- why: Roberts, Lingenfelter & Clerk, PRX Quantum 2, 020336 (2021): hidden time-reversal symmetry in driven-dissipative systems. Contains explicit closed-form TFD correlator asymmetries for a Rabi-driven qubit (Eqs. 32-33, thermal generalization Eqs. 71-74), which I reproduced exactly in the sandbox from a 4x4 Liouvillian. Natural extensions: nonzero detuning, dephasing noise, other Pauli pairs, or the Kerr/parametric cavity models of Sec. VI-VII. All six checks pass.

## s1eval-20261202T052246-stat-mech-1: 2304.09348v2 — The cost of stochastic resetting

- subfield_fit: PASS (code+llm) — code: primary category cond-mat.stat-mech is a target category; judgment: Stochastic process (diffusion with Poissonian resetting, first passage, renewal theory) — core non-equilibrium stat-mech.
- parseable_format: PASS (code) — LaTeX source parsed: 95 numbered equations, 18 sections
- substance: PASS (code+llm) — code: 95 numbered equations (>= 10), 22 pages; judgment: Derives a renewal equation for the joint law of resets, first-passage time and cost, and closed-form mean costs for linear, quadratic, power and exponential cost functions plus a power-law tail asymptotic.
- veracity: PASS (code+llm) — code: published: J. Phys. A: Math. Theor. 56 395001 (2023); judgment: Published in J. Phys. A 56, 395001 (2023); authors Evans and Majumdar are leading experts on resetting; I re-derived Eqs. (25), (37), (52) numerically.
- novelty: PASS (code+llm) — code: not in lineage memory (base id, SHA-256 and source URL all new); judgment: Lineage memory is empty; no prior scenario to repeat.
- solvability: PASS (code+llm) — code: cited result exists: Eq. (52) in Sec. 6; judgment: Mean total cost follows from Eq. (19) with the closed-form propagator (17) via elementary integrals; verified in sandbox for exponential, linear and quadratic costs.
- target: Closed-form mean total resetting cost for exponential cost per reset, <C>_exp(gamma, delta), valid for gamma*delta>1 (diverging at gamma*delta=1) ({'section': '6', 'equation_number': '52'})
- sketch: Use <C> = r e^{alpha0 x0} ∫_0^∞ dx c(|x-x0|) G0~(x,r|x0) (Eq. 19 with W from Eq. 7) and the Laplace-transformed absorbing-boundary propagator Eq. (17); split integral at x=x0 and integrate exponentials symbolically with sympy; check with mpmath quadrature (done: gamma=1.7, delta=0.9 gives 10.2905 both ways).
- why: Sunil, Blythe, Evans, Majumdar, "The cost of stochastic resetting" (J. Phys. A 2023, cond-mat.stat-mech). Renewal framework with closed-form mean resetting costs (Eqs. 25, 37, 52), optimal-rate transcendental equations (35, 38, 57) and power-law tail (53); all checked numerically in sandbox. Naturally supports modified-result or method-on-system challenges (other cost functions, drift, other geometries) with exact answers.

## s1eval-20261202T052246-stat-mech-2: 2502.03225v1 — Nested Stochastic Resetting: Nonequilibrium Steady-states and Exact Correlations

- subfield_fit: PASS (code+llm) — code: primary category cond-mat.stat-mech is a target category; judgment: Stochastic resetting of coupled diffusions, nonequilibrium steady states and exact correlations: core stat-mech (stochastic processes/NESS).
- parseable_format: PASS (code) — LaTeX source parsed: 19 numbered equations, 0 sections
- substance: PASS (code+llm) — code: 19 numbered equations (>= 10), 6 pages; judgment: Derives NESS distributions (Eq. 6), closed-form moments (Eq. 8-11), and exact two-point correlators via a mapping to a discrete random walk (Eqs. 14-16), with SI derivations.
- veracity: PASS (code+llm) — code: not withdrawn; unpublished preprint (no journal-ref or DOI); judgment: Coherent derivations by Imperial College group (T. Bertrand, established in active/stochastic matter); OpenAlex lists it as published in PRL; I independently verified Eqs. 14-16 against a moment-hierarchy recursion in exact arithmetic (perfect agreement).
- novelty: PASS (code+llm) — code: not in lineage memory (base id, SHA-256 and source URL all new); judgment: Lineage has no recorded scenarios; prior anchor 2304.09348 concerns cost of resetting/first-passage of a single particle, whereas this is many-particle nested resetting correlations.
- solvability: PASS (code+llm) — code: cited result exists: Eq. (14); judgment: Exact rational correlators <x_n x_{n+j}> follow from Eqs. 14-16 and are independently reproducible by a closed linear moment hierarchy; easily modified (e.g. different P0 variance, unequal rates, first moments with drift).
- target: Exact steady-state two-point correlator <x_n x_{n+j}> = sum_m alpha_m^{n,n+j} <x_m^2> with alpha coefficients from the random-walk meeting probabilities, and <x_m^2>=2m/alpha^2 ({'equation_number': '14', 'note': 'coefficients in Eqs. 16a-16b; variance Eq. 9'})
- sketch: Write the stationary moment hierarchy from the Fokker-Planck/Ito dynamics: 0 = 2D - r C_nn + r C_{n-1,n-1}, and for n≠m 0 = -2r C_nm + r C_{n-1,m} + r C_{n,m-1} with C_{0,m}=0 (delta P0). Solve recursively with exact rationals (sympy/fractions) and compare to Eqs. 14-16; verified in sandbox for n<=5, j<=4.
- why: Nested stochastic resetting (Alston, Britton, Bertrand): exact NESS distributions, moments and two-point correlators (Eqs. 6-18) for a chain of diffusions that reset unilaterally. The correlators of Eqs. 14-16 were independently reproduced in exact rational arithmetic using a stationary moment hierarchy. The model is easy to vary (unequal rates or diffusivities, finite sigma0, drift, higher-order correlators), which suits auto-graded challenges. Its many-particle correlation focus is distinct from the previous single-particle resetting-cost anchor.

## s1eval-20261202T052246-stat-mech-3: 2307.06770v2 — Current fluctuations in a partially asymmetric simple exclusion process with a defect particle

- subfield_fit: PASS (code+llm) — code: primary category cond-mat.stat-mech is a target category; judgment: Integrable driven lattice gas (PASEP with defect) on a ring; current large deviations via Bethe ansatz — core non-equilibrium stat-mech.
- parseable_format: PASS (code) — LaTeX source parsed: 161 numbered equations, 33 sections
- substance: PASS (code+llm) — code: 161 numbered equations (>= 10), 17 pages; judgment: Full functional Bethe ansatz derivation (beyond-equator equations, perturbative expansion in C, contour integrals, saddle-point asymptotics) of current and diffusion constant.
- veracity: PASS (code+llm) — code: published: Phys. Rev. E 109, 024127 (2024); judgment: Published in PRE; Evans and Mallick are leading experts on exclusion processes; I verified Eq. (72) exactly against a direct Markov-chain steady state.
- novelty: PASS (code+llm) — code: not in lineage memory (base id, SHA-256 and source URL all new); judgment: Lineage memory has no prior scenarios; this paper/system is not used before.
- solvability: PASS (code+llm) — code: cited result exists: Eq. (72) in Sec. V C; judgment: Exact finite-size current formula (72) and asymptotics (9a,9b,12a,12b) are closed forms reproducible in sandbox; finite-size results checkable by diagonalizing the (tilted) generator for small L.
- target: Exact finite-size mean current of normal particles J_BA(L,M,alpha,x) in the PASEP with a defect particle, and its large-L asymptotics (localized vs shock phase) ({'section': 'V C', 'equation_number': '72'})
- sketch: Build the Markov generator for 1 defect + M normal particles on a ring of L+1 sites with rates of Eq. (1), compute its stationary state and the mean hop current of normal particles (Y2); compare with Eq. (72) (verified: e.g. L=5,M=2,alpha=0.5,x=0.3 gives J=0.66017897 both ways). Diffusion constant (6b) obtainable from second derivative of top eigenvalue of tilted generator; asymptotic forms (9a-b), (12a-b) by saddle point / pole analysis of contour integrals (73)-(77).
- why: Lobaskin–Evans–Mallick (PRE 2024): exact functional Bethe ansatz derivation of the current and diffusion constant for a PASEP ring with a defect particle. It gives a closed-form finite-size current, Eq. (72), and asymptotics in the localized and shock phases, Eqs. (9), (12), (13). I checked Eq. (72) against direct Markov-generator stationary states for small systems and it matched to machine precision. That makes it easy to auto-grade modified-result or omitted-step challenges, for example the diffusion constant from the tilted generator, phase boundaries, or variants of the defect rates.
