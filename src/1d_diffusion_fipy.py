"""
1D Diffusion Simulation — FiPy (Explicit Scheme)
=================================================
Solves the 1D diffusion equation:

    ∂φ/∂t = D · ∂²φ/∂x²

Uses an *explicit* finite-volume method via the FiPy library and
compares the numerical result to the exact analytical solution.

Boundary conditions (Dirichlet):
    φ(x=0, t) = 1.0   (left wall, constant source)
    φ(x=L, t) = 0.0   (right wall, zero sink)

Initial condition:
    φ(x, t=0) = 0.0   (domain starts empty)

Analytical solution (semi-infinite approximation):
    φ_analytical(x, t) = 1 − erf( x / (2√(Dt)) )

Output:
    - Plot saved as  1d_diffusion_fipy.png

Usage:
    pip install fipy scipy matplotlib
    python 1d_diffusion_fipy.py
"""

from fipy import Grid1D, CellVariable, TransientTerm, ExplicitDiffusionTerm
import numpy as np
from scipy.special import erf
import matplotlib.pyplot as plt


# ─── Parameters ──────────────────────────────────────────────────────────────
NX      = 50       # Number of finite-volume cells
DX      = 1.0      # Cell width  (arbitrary length units)
D       = 1.0      # Diffusion coefficient
N_STEPS = 100      # Number of time steps to advance

# Stability criterion for the explicit scheme:  dt < dx² / (2·D)
# We take 90 % of the stability limit to stay safely inside.
DT = 0.9 * DX**2 / (2.0 * D)

# ─── Mesh & Field Variable ────────────────────────────────────────────────────
mesh = Grid1D(nx=NX, dx=DX)
phi  = CellVariable(name="phi", mesh=mesh, value=0.0)

# ─── Boundary Conditions (Dirichlet) ─────────────────────────────────────────
phi.constrain(1.0, mesh.facesLeft)    # φ = 1  at  x = 0
phi.constrain(0.0, mesh.facesRight)   # φ = 0  at  x = L

# ─── PDE: ∂φ/∂t = D · ∇²φ  (explicit in time) ───────────────────────────────
eq = TransientTerm() == ExplicitDiffusionTerm(coeff=D)

# ─── Time Integration ────────────────────────────────────────────────────────
for _ in range(N_STEPS):
    eq.solve(var=phi, dt=DT)

t_total = DT * N_STEPS    # Total elapsed simulation time

# ─── Analytical Solution ─────────────────────────────────────────────────────
x = mesh.cellCenters[0]
phi_analytical = 1.0 - erf(x / (2.0 * np.sqrt(D * t_total)))

# ─── Visualisation ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, phi.value,      "o-", label="Numerical (FiPy, explicit)", markersize=4)
ax.plot(x, phi_analytical, "-",  label="Analytical  φ = 1 − erf(…)", linewidth=2)

ax.set_xlabel("x  (length units)")
ax.set_ylabel("φ  (field value)")
ax.set_title(
    f"1D Diffusion — Numerical vs Analytical\n"
    f"D = {D},  dx = {DX},  dt = {DT:.4f},  t = {t_total:.2f}  ({N_STEPS} steps)"
)
ax.legend()
ax.grid(True)
fig.tight_layout()
fig.savefig("1d_diffusion_fipy.png", dpi=150)
plt.show()
print("Plot saved → 1d_diffusion_fipy.png")
