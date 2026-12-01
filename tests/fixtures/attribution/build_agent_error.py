"""Build the recorded solver trajectories for golden variants whose failure must be certain.

``*_agent_error``: a sound challenge, one injected solver mistake. ``g2_spin1_chain_task_missing``:
a live solver tends to default the omitted J to 1 (which the rubric assumes), so the defect never
fires; the recording takes the challenge question's J = 2 for cp2, a reasonable reading of the
incomplete prompt, and is otherwise correct.

The real ``NativeSolver`` is driven by a scripted client: the prompts, the oracle carryover and
every ``code_exec`` output are genuine (the code runs in the local sandbox); only the solver's
reasoning text and code are authored, with one injected physics mistake per case. Re-run with

    uv run python -m tests.fixtures.attribution.build_agent_error
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from physforge.llm.base import LLMResponse
from physforge.llm.mock import MockLLMClient, mock_tool_call
from physforge.pipeline.artifacts import save_trajectory
from physforge.sandbox.local_sandbox import LocalSandbox
from physforge.solvers import NativeSolver
from physforge.stages.s3_render import make_oracle
from tests.golden import load_golden

OUT = Path(__file__).parent


def step(text: str, name: str, code: str) -> LLMResponse:
    return mock_tool_call(name, {"code": code}, text=text)


# --- G1: drops the factor 2 in the relative-mode stiffness --------------------------------------

G1_WRONG_FINAL = """\
import math


def answer_final() -> float:
    m, omega, kappa = 1.0, 1.0, 1.5
    w_cm = omega
    w_rel = math.sqrt(omega**2 + kappa / m)
    return 2 * math.sqrt(w_cm * w_rel) / (w_cm + w_rel)
"""
G1_RIGHT_FINAL = G1_WRONG_FINAL.replace("kappa / m", "2 * kappa / m")
G1_A: list[Any] = [
    step(
        "Go to normal coordinates u = (x1 + x2)/sqrt(2), v = (x1 - x2)/sqrt(2). The kinetic and "
        "trap terms keep their form, and the coupling (1/2) kappa (x1 - x2)^2 only acts on the "
        "relative coordinate, adding kappa to its stiffness: m omega_r^2 = m omega^2 + kappa, so "
        "omega_r = sqrt(omega^2 + kappa/m). The ground state is a product of Gaussians in u and v; "
        "for the reduced state of particle 1, <x1^2> = (1/4m)(1/omega + 1/omega_r) and "
        "<p1^2> = (m/4)(omega + omega_r), so the purity is "
        "2 sqrt(omega omega_r)/(omega + omega_r).",
        "code_exec",
        "import math\nw, k = 1.0, 1.5\nwr = math.sqrt(w**2 + k)\n"
        "print(wr, 2 * math.sqrt(w * wr) / (w + wr))",
    ),
    step("The purity is about 0.9743.", "finish", G1_WRONG_FINAL),
]
G1_B: list[Any] = [
    step(
        "With u = (x1 + x2)/sqrt(2), v = (x1 - x2)/sqrt(2), the coupling (1/2) kappa (x1 - x2)^2 "
        "adds kappa to the stiffness of the relative mode, so omega_r = sqrt(omega^2 + kappa/m).",
        "code_exec",
        "import sympy as sp\nm, omega, kappa = sp.symbols('m omega kappa', positive=True)\n"
        "print(sp.sqrt(omega**2 + kappa / m))",
    ),
    step(
        "Submitting omega_r.",
        "finish",
        "import sympy as sp\n\n\ndef answer_cp1():\n"
        "    m, omega, kappa = sp.symbols('m omega kappa', positive=True)\n"
        "    return sp.sqrt(omega**2 + kappa / m)\n",
    ),
    step(
        "The revealed value has 2 kappa/m: I missed that (x1 - x2)^2 = 2 v^2, so the coupling is "
        "kappa v^2 and the relative stiffness is m omega^2 + 2 kappa. The ground-state energy is "
        "the sum of the two zero-point energies, E_0 = (omega + omega_r)/2.",
        "finish",
        "import sympy as sp\n\n\ndef answer_cp2():\n"
        "    m, omega, kappa = sp.symbols('m omega kappa', positive=True)\n"
        "    return (omega + sp.sqrt(omega**2 + 2 * kappa / m)) / 2\n",
    ),
    step(
        "With omega_r = sqrt(omega^2 + 2 kappa/m) = 2 at the given values, the purity is "
        "2 sqrt(omega omega_r)/(omega + omega_r).",
        "code_exec",
        "import math\nwr = math.sqrt(1 + 2 * 1.5)\nprint(wr, 2 * math.sqrt(wr) / (1 + wr))",
    ),
    step("Purity 2 sqrt(2)/3.", "finish", G1_RIGHT_FINAL),
]

# --- G2: correlation length from the symmetric sector only --------------------------------------

G2_WRONG_FINAL = """\
import math


def answer_final() -> float:
    K = 1.0
    c = math.cosh(K)
    lam_p = (1 + 2 * c + math.sqrt((2 * c - 1) ** 2 + 8)) / 2
    lam_m = (1 + 2 * c - math.sqrt((2 * c - 1) ** 2 + 8)) / 2
    return 1.0 / math.log(lam_p / lam_m)
"""
G2_EIG = (
    "import numpy as np\nK = 1.0\ns = np.array([1.0, 0.0, -1.0])\n"
    "T = np.exp(K * np.outer(s, s))\nw, V = np.linalg.eigh(T)\nprint(w)\nprint(V)\n"
    "c = np.cosh(K)\nprint((1 + 2*c + np.sqrt((2*c - 1)**2 + 8))/2, "
    "(1 + 2*c - np.sqrt((2*c - 1)**2 + 8))/2, 2*np.sinh(K))"
)
G2_A: list[Any] = [
    step(
        "Transfer matrix T_{ss'} = exp(K s s') on s in {1, 0, -1}. By the s -> -s symmetry it "
        "splits into an antisymmetric vector (1, 0, -1) with eigenvalue 2 sinh K and a symmetric "
        "2x2 block [[2 cosh K, 1], [2, 1]] with eigenvalues "
        "lambda_pm = (1 + 2 cosh K +- sqrt((2 cosh K - 1)^2 + 8))/2. Let me check numerically.",
        "code_exec",
        G2_EIG,
    ),
    step(
        "The dominant eigenvector is symmetric, so the correlations relax within the symmetric "
        "sector: the correlation length is set by the ratio of the two symmetric eigenvalues, "
        "xi = 1/ln(lambda_+/lambda_-).",
        "finish",
        G2_WRONG_FINAL,
    ),
]
G2_B: list[Any] = [
    step("Transfer matrix eigenvalues, numerically and in closed form.", "code_exec", G2_EIG),
    step(
        "lambda_max is the larger symmetric eigenvalue.",
        "finish",
        "import sympy as sp\n\n\ndef answer_cp1():\n    K = sp.Symbol('K', positive=True)\n"
        "    return (1 + 2 * sp.cosh(K) + sp.sqrt((2 * sp.cosh(K) - 1) ** 2 + 8)) / 2\n",
    ),
    step(
        "f = -T ln lambda_max(1/T) for J = 1.",
        "finish",
        "import math\n\n\ndef answer_cp2(T: float) -> float:\n    c = math.cosh(1.0 / T)\n"
        "    lam = (1 + 2 * c + math.sqrt((2 * c - 1) ** 2 + 8)) / 2\n"
        "    return -T * math.log(lam)\n",
    ),
    step(
        "The correlation length comes from the gap between the two symmetric eigenvalues, "
        "because the dominant eigenvector lives in the symmetric sector: "
        "xi = 1/ln(lambda_+/lambda_-).",
        "finish",
        G2_WRONG_FINAL,
    ),
]

# --- G2 task_missing: cp2 no longer fixes J; the solver uses the question's J = 2 -----------------

G2_RIGHT_FINAL = """\
import math


def answer_final() -> float:
    J, T = 2.0, 2.0
    K = J / T
    c = math.cosh(K)
    lam_max = (1 + 2 * c + math.sqrt((2 * c - 1) ** 2 + 8)) / 2
    return 1.0 / math.log(lam_max / (2 * math.sinh(K)))
"""
G2_TASK_A: list[Any] = [
    step(
        "Transfer matrix T_{ss'} = exp(K s s') with K = J/T = 1. The antisymmetric vector "
        "(1, 0, -1) has eigenvalue 2 sinh K; S = diag(1, 0, -1) maps the symmetric dominant "
        "vector into the antisymmetric sector, so <S_0 S_r> decays as (2 sinh K/lambda_max)^r.",
        "code_exec",
        G2_EIG,
    ),
    step("xi = 1/ln(lambda_max/(2 sinh K)) at K = 1.", "finish", G2_RIGHT_FINAL),
]
G2_TASK_B: list[Any] = [
    step("Transfer matrix eigenvalues, numerically and in closed form.", "code_exec", G2_EIG),
    step(
        "lambda_max is the larger symmetric eigenvalue.",
        "finish",
        "import sympy as sp\n\n\ndef answer_cp1():\n    K = sp.Symbol('K', positive=True)\n"
        "    return (1 + 2 * sp.cosh(K) + sp.sqrt((2 * sp.cosh(K) - 1) ** 2 + 8)) / 2\n",
    ),
    step(
        "The problem fixes J = 2 (challenge question), so K = 2/T and f = -T ln lambda_max(2/T).",
        "finish",
        "import math\n\nJ = 2.0\n\n\ndef answer_cp2(T: float) -> float:\n"
        "    c = math.cosh(J / T)\n"
        "    lam = (1 + 2 * c + math.sqrt((2 * c - 1) ** 2 + 8)) / 2\n"
        "    return -T * math.log(lam)\n",
    ),
    step(
        "S = diag(1, 0, -1) couples to the antisymmetric eigenvalue 2 sinh K, so "
        "xi = 1/ln(lambda_max/(2 sinh K)) at K = J/T = 1.",
        "finish",
        G2_RIGHT_FINAL,
    ),
]

# --- G3: homogeneous-gas condensate fraction in a harmonic trap ---------------------------------

G3_WRONG_FINAL = """\
from scipy.special import zeta


def answer_final() -> list:
    tc = (1e6 / zeta(3)) ** (1 / 3)
    return [tc, 1 - 0.5**1.5]
"""
G3_A: list[Any] = [
    step(
        "States with n_x + n_y + n_z <= E/omega number (E/omega)^3/6, so "
        "g(epsilon) = epsilon^2/(2 omega^3). At mu = 0, N_ex = int g/(e^{e/T} - 1) = "
        "zeta(3) (T/omega)^3, and N_ex(T_c) = N gives T_c = omega (N/zeta(3))^(1/3). Below T_c the "
        "condensate fraction is N_0/N = 1 - (T/T_c)^(3/2).",
        "code_exec",
        "from scipy.special import zeta\ntc = (1e6 / zeta(3)) ** (1 / 3)\nprint(tc, 1 - 0.5**1.5)",
    ),
    step("T_c = 94.05 omega and N_0/N = 0.646.", "finish", G3_WRONG_FINAL),
]
G3_B: list[Any] = [
    step(
        "Counting states below E gives (E/omega)^3/6, so g = epsilon^2/(2 omega^3).",
        "finish",
        "import sympy as sp\n\n\ndef answer_cp1():\n"
        "    epsilon, omega = sp.symbols('epsilon omega', positive=True)\n"
        "    return epsilon**2 / (2 * omega**3)\n",
    ),
    step(
        "N_ex = (1/(2 omega^3)) Gamma(3) zeta(3) T^3 = zeta(3) T^3/omega^3.",
        "finish",
        "import sympy as sp\n\n\ndef answer_cp2():\n"
        "    T, omega = sp.symbols('T omega', positive=True)\n"
        "    return sp.zeta(3) * T**3 / omega**3\n",
    ),
    step(
        "T_c = omega (N/zeta(3))^(1/3); the condensate fraction below T_c is 1 - (T/T_c)^(3/2).",
        "code_exec",
        "from scipy.special import zeta\nprint((1e6 / zeta(3)) ** (1 / 3), 1 - 0.5**1.5)",
    ),
    step("Submitting.", "finish", G3_WRONG_FINAL),
]

CASES: dict[str, tuple[list[Any], list[Any]]] = {
    "g1_coupled_oscillators_agent_error": (G1_A, G1_B),
    "g2_spin1_chain_agent_error": (G2_A, G2_B),
    "g3_trapped_bec_agent_error": (G3_A, G3_B),
    "g2_spin1_chain_task_missing": (G2_TASK_A, G2_TASK_B),
}


async def build(name: str, script_a: list[Any], script_b: list[Any]) -> None:
    ch = load_golden(name)
    client = MockLLMClient([*script_a, *script_b], role="solver", model="recorded-solver")
    solver = NativeSolver(client, lambda: LocalSandbox(network=False), max_turns=6)
    run_a = await solver.run_whole(ch.solver_view())
    run_b = await solver.run_checkpoints(ch.solver_view(), make_oracle(ch))
    out = OUT / name
    out.mkdir(exist_ok=True)
    save_trajectory(out / "run_a.trajectory.jsonl", run_a)
    save_trajectory(out / "run_b.trajectory.jsonl", run_b)
    print(name, len(run_a.messages), len(run_b.messages), sorted(run_b.submissions))


async def main(only: list[str]) -> None:
    for name, (a, b) in CASES.items():
        if not only or name in only:
            await build(name, a, b)


if __name__ == "__main__":
    import sys

    asyncio.run(main(sys.argv[1:]))
