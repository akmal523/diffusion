"""
Diffusion Analysis — Crank–Nicholson & 2-D Stationary
=======================================================
Source: Computational Materials Science 2 – Numerische Übungen
        Wintersemester 2024/25  (cleaned and bug-fixed version)

Sections
--------
1. Helper functions
2. 1D time-dependent diffusion  — analytical solution (diffusion couple)
3. 1D time-dependent diffusion  — Crank–Nicholson numerical scheme
4. Comparison: analytical vs numerical
5. 2D stationary diffusion      — finite-volume solver (bug-fixed)

Usage:
    pip install numpy scipy matplotlib
    python diffusion_analysis.py

Bug-fixes applied (see RESULTS.txt for details):
    - div_solve() made fully self-contained (no global K)
    - graph_field() now called with the correct 2-D solution array
    - c_dif_coup() keyword corrected: c0 → c_0
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf


# ─────────────────────────────────────────────────────────────────────────────
# 1.  HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def c_dif_coup(x, t, c_0=1.0, D=1.0):
    """Analytical solution for the 1-D diffusion-couple problem.

    Initial condition:  c(x, 0) = c_0 · Θ(x)
    (step function: concentration = 0 for x < 0, c_0 for x ≥ 0)

    Parameters
    ----------
    x   : float or ndarray  — position(s) at which c is evaluated
    t   : float             — time at which c is evaluated
    c_0 : float             — reference concentration  (default 1.0)
    D   : float             — diffusion coefficient    (default 1.0)

    Returns
    -------
    ndarray or float        — concentration c(x, t)
    """
    t = np.where(np.asarray(t) < 1e-6, 1e-6, t)   # guard against t = 0
    arg = 0.5 * x / np.sqrt(D * t)
    return 0.5 * c_0 * (1.0 + erf(arg))


def graph_field(cn, shape, xdim, ydim, title="Concentration field"):
    """Colour-map of a 2-D steady-state concentration field.

    Parameters
    ----------
    cn    : 1-D ndarray  — flattened concentration values (length N×M)
    shape : (N, M)       — grid dimensions (N points in x, M in y)
    xdim  : float        — physical width  in x  (µm)
    ydim  : float        — physical height in y  (µm)
    title : str          — plot title
    """
    fs = 12
    N, M = shape
    cmat = cn.reshape(N, M)
    cn0  = np.max(cn)
    xv   = np.linspace(0, xdim, N, endpoint=False)
    yv   = np.linspace(0, ydim, M, endpoint=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmesh = ax.pcolormesh(xv, yv, cmat, shading="auto", vmin=0.0, vmax=cn0)
    plt.colorbar(cmesh, ax=ax)

    ax.set_title(title, fontsize=fs)
    ax.set_xlabel(r"x-position ($\mu$m)", fontsize=fs)
    ax.set_ylabel(r"y-position ($\mu$m)", fontsize=fs)
    ax.axis("equal")
    plt.tight_layout()
    plt.show()


def graph_time(cn, title="Concentration evolution"):
    """Colour-map of a 1-D time-dependent concentration in the x–t plane.

    Parameters
    ----------
    cn    : 2-D ndarray  — shape (n_timesteps, n_cells)
    title : str          — plot title
    """
    fs = 12
    cn0 = np.max(cn)

    fig, ax = plt.subplots(figsize=(10, 8))
    cmesh = ax.pcolormesh(cn, shading="auto", vmin=0.0, vmax=cn0)
    plt.colorbar(cmesh, ax=ax)

    ax.set_title(title, fontsize=fs)
    ax.set_xlabel("x-position (a.u.)", fontsize=fs)
    ax.set_ylabel("time (a.u.)", fontsize=fs)
    ax.axis("scaled")
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# 2.  1-D TIME-DEPENDENT DIFFUSION — ANALYTICAL SOLUTION
# ─────────────────────────────────────────────────────────────────────────────

def plot_analytical_1d():
    """Plot the analytical diffusion-couple solution at three time snapshots."""
    times = [0.1, 1.0, 10.0]
    x     = np.linspace(-5, 5, 100)
    cols  = ["b", "r", "k"]

    fig, ax = plt.subplots(figsize=(10, 8))
    for col, t in zip(cols, times):
        conc = c_dif_coup(x, t)
        ax.plot(x, conc, label=f"t = {t}", c=col)

    ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("concentration")
    ax.set_title("Analytical solution — 1-D diffusion couple")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig("analytical_1d.png", dpi=150)
    plt.show()
    print("Plot saved → analytical_1d.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  1-D TIME-DEPENDENT DIFFUSION — CRANK–NICHOLSON NUMERICAL SCHEME
# ─────────────────────────────────────────────────────────────────────────────

def solve_crank_nicholson_1d():
    """Solve ∂c/∂t = D · ∂²c/∂x² with the Crank–Nicholson (θ = 0.5) scheme.

    Domain     : x ∈ [0, A_len]
    Left BC    : Dirichlet  c(0, t)     = c0      (constant source)
    Right BC   : Neumann    ∂c/∂x|_{L} = 0       (zero-flux)
    IC         : c(x, 0)               = 0

    Returns
    -------
    c    : ndarray, shape (R, N)  — concentration at each timestep
    xv   : ndarray, shape (N,)   — cell-centre positions
    dt   : float                  — time-step size
    t_end: float                  — end time
    c0   : float                  — boundary concentration
    Dc   : float                  — diffusion coefficient
    """
    # ── Simulation parameters ──────────────────────────────────────────────
    A_len = 100.0    # Domain length
    t_end = 6000.0   # End time
    N     = 50       # Spatial cells
    R     = 20       # Time steps
    Dc    = 1e-1     # Diffusion coefficient
    c0    = 1.0      # Left-boundary concentration
    flux_b = 0.0     # Right-boundary flux

    dx   = A_len / N
    dt   = t_end / R
    r    = 0.5 * Dc * dt / dx**2    # Crank–Nicholson parameter

    # ── Allocate arrays ─────────────────────────────────────────────────────
    c  = np.zeros((R, N))
    Am = np.zeros((N, N))   # Left-hand-side  matrix  (implicit part)
    Bm = np.zeros((N, N))   # Right-hand-side matrix  (explicit part)
    qm = np.zeros(N)        # Source vector (boundary contributions)

    # ── Interior nodes ───────────────────────────────────────────────────────
    for i in range(1, N - 1):
        Am[i, i-1] = -r;        Am[i, i] = 1.0 + 2.0*r;  Am[i, i+1] = -r
        Bm[i, i-1] =  r;        Bm[i, i] = 1.0 - 2.0*r;  Bm[i, i+1] =  r

    # ── Left BC — Dirichlet: c = c0 ──────────────────────────────────────────
    qm[0]    += r * c0
    Am[0, 0]  = 1.0 + 2.0*r;   Am[0, 1] = -r
    Bm[0, 0]  = 1.0 - 2.0*r;   Bm[0, 1] =  r

    # ── Right BC — Neumann: flux = 0 ─────────────────────────────────────────
    Am[N-1, N-1] = 1.0 + r;    Am[N-1, N-2] = -r
    Bm[N-1, N-1] = 1.0 - r;    Bm[N-1, N-2] =  r

    # ── Time march ───────────────────────────────────────────────────────────
    cn1 = np.zeros(N)
    time = np.linspace(0.0, t_end, num=R)
    for i, _ in enumerate(time):
        f   = Bm @ cn1 + qm
        cn1 = np.linalg.solve(Am, f)
        c[i, :] = cn1

    xv = np.linspace(0.0, A_len, num=N)
    return c, xv, dt, t_end, c0, Dc


# ─────────────────────────────────────────────────────────────────────────────
# 4.  COMPARISON — ANALYTICAL vs NUMERICAL
# ─────────────────────────────────────────────────────────────────────────────

def compare_1d(c, xv, dt, t_end, c0, Dc):
    """Overlay analytical and numerical profiles at three time snapshots."""
    Nt   = 3
    times = np.linspace(dt, t_end - dt, Nt)
    cols  = ["b", "r", "k"]
    A_len = xv[-1] + (xv[1] - xv[0])   # recover domain length from xv

    # ── x–t colour map ───────────────────────────────────────────────────────
    graph_time(c, title="Concentration evolution  (Crank–Nicholson)")

    # ── Line profiles ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 8))
    for col, t in zip(cols, times):
        # Analytical
        conc = c_dif_coup(xv - 0.5 * A_len, t, c_0=c0, D=Dc)
        ax.plot(xv, conc,
                label=f"analytical, t = {t:.0f}", c=col, linewidth=2)
        # Numerical
        ti = int(t / dt)
        ti = min(ti, c.shape[0] - 1)
        ax.plot(xv, c[ti, :],
                label=f"numerical, t = {ti * dt:.0f}", c=col,
                linestyle="dashed", linewidth=1.5)

    ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("concentration")
    ax.set_title("Crank–Nicholson vs analytical — 1-D diffusion couple")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig("comparison_1d.png", dpi=150)
    plt.show()
    print("Plot saved → comparison_1d.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  2-D STATIONARY DIFFUSION — FINITE-VOLUME SOLVER
# ─────────────────────────────────────────────────────────────────────────────

def div_solve_2d(N, M, A_len, B_len, c0, flux_b=0.0):
    """Solve the 2-D Laplace (stationary diffusion) equation.

    PDE:   ∂²c/∂x² + ∂²c/∂y² = 0

    Boundary conditions:
        x = 0     → Dirichlet  c = 0   (left wall, zero source)
        x = A_len → Dirichlet  c = c0  (right wall, constant source)
        y = 0     → Neumann    ∂c/∂y = flux_b  (bottom, zero-flux by default)
        y = B_len → Neumann    ∂c/∂y = 0       (top, zero-flux)

    Analytical solution: c(x, y) = c0 · x / A_len  (linear 1-D profile)

    Parameters
    ----------
    N, M   : int   — grid points in x and y
    A_len  : float — domain size in x
    B_len  : float — domain size in y
    c0     : float — Dirichlet value on right boundary
    flux_b : float — Neumann value on bottom boundary (default 0)

    Returns
    -------
    c : ndarray, shape (N*M,)  — flattened concentration field
    """
    K   = N * M
    dx  = A_len / N
    dy  = B_len / M
    dx2 = 1.0 / dx**2
    dy2 = 1.0 / dy**2

    f  = np.zeros(K)
    Am = np.zeros((K, K))

    # ── Interior nodes ───────────────────────────────────────────────────────
    for i in range(1, N - 1):
        for j in range(1, M - 1):
            a = i + j * N
            Am[a, a - N] = dy2
            Am[a, a - 1] = dx2
            Am[a, a    ] = -2.0 * (dx2 + dy2)
            Am[a, a + 1] = dx2
            Am[a, a + N] = dy2

    # ── Left boundary  (x=0): Dirichlet c = 0 ────────────────────────────────
    for j in range(1, M - 1):
        a = 0 + j * N
        Am[a, a - N] = dy2
        Am[a, a    ] = -2.0 * (dx2 + dy2)
        Am[a, a + 1] = dx2
        Am[a, a + N] = dy2
        # no contribution from c=0 on the left

    # ── Right boundary  (x=A_len): Dirichlet c = c0 ──────────────────────────
    for j in range(1, M - 1):
        a = (N - 1) + j * N
        Am[a, a - N] = dy2
        Am[a, a - 1] = dx2
        Am[a, a    ] = -2.0 * (dx2 + dy2)
        Am[a, a + N] = dy2
        f[a] -= c0 * dx2

    # ── Bottom boundary  (y=0): Neumann ∂c/∂y = flux_b ──────────────────────
    for i in range(1, N - 1):
        Am[i, i - 1] = dx2
        Am[i, i    ] = -2.0 * dx2 - dy2
        Am[i, i + 1] = dx2
        Am[i, i + N] = dy2
        f[i] -= flux_b

    # ── Top boundary  (y=B_len): Neumann ∂c/∂y = 0 ───────────────────────────
    for i in range(1, N - 1):
        a = i + N * (M - 1)
        Am[a, a - N] = dy2
        Am[a, a - 1] = dx2
        Am[a, a    ] = -2.0 * dx2 - dy2
        Am[a, a + 1] = dx2

    # ── Corner nodes ──────────────────────────────────────────────────────────
    # bottom-left  (i=0,   j=0)
    Am[0, 0] = -2.0 * dx2 - dy2
    Am[0, 1] = dx2
    Am[0, N] = dy2
    f[0] -= flux_b

    # top-left  (i=0, j=M-1)
    a = (M - 1) * N
    Am[a, a - N] = dy2
    Am[a, a    ] = -2.0 * dx2 - dy2
    Am[a, a + 1] = dx2

    # bottom-right  (i=N-1, j=0)
    a = N - 1
    Am[a, a - 1] = dx2
    Am[a, a    ] = -2.0 * dx2 - dy2
    Am[a, a + N] = dy2
    f[a] -= c0 * dx2

    # top-right  (i=N-1, j=M-1)
    a = M * N - 1
    Am[a, a - N] = dy2
    Am[a, a - 1] = dx2
    Am[a, a    ] = -2.0 * dx2 - dy2
    f[a] -= c0 * dx2 + flux_b

    return np.linalg.solve(Am, f)


def solve_and_plot_2d():
    """Run the 2-D solver, show colour map, and compare mid-line with analytics."""
    N, M   = 50, 50
    A_len  = 1.0
    B_len  = 1.0
    c0     = 1.0

    c_2d = div_solve_2d(N, M, A_len, B_len, c0)

    # ── 2-D colour map ───────────────────────────────────────────────────────
    graph_field(c_2d.reshape(N, M).T, (M, N), A_len, B_len,
                title="2-D stationary diffusion — concentration field")

    # ── Mid-line profile (y = B_len/2) vs analytical c = c0·x/A_len ─────────
    dx = A_len / N
    xv = np.linspace(dx / 2, A_len - dx / 2, N)
    mid_row = c_2d.reshape(N, M)[:, M // 2]

    x_analytical = np.linspace(0, A_len, 200)
    c_analytical = c0 * x_analytical / A_len   # linear analytical solution

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xv,           mid_row,      "b-o", markersize=4, label="Numerical (mid-row)")
    ax.plot(x_analytical, c_analytical, "r--",               label="Analytical  c = c₀·x/L")
    ax.set_xlabel("x")
    ax.set_ylabel("concentration")
    ax.set_title("2-D stationary diffusion — mid-line profile vs analytical")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig("stationary_2d_midline.png", dpi=150)
    plt.show()
    print("Plot saved → stationary_2d_midline.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Section 2: Analytical 1-D diffusion couple ===")
    plot_analytical_1d()

    print("\n=== Section 3 + 4: Crank–Nicholson 1-D + comparison ===")
    c, xv, dt, t_end, c0, Dc = solve_crank_nicholson_1d()
    compare_1d(c, xv, dt, t_end, c0, Dc)

    print("\n=== Section 5: 2-D stationary diffusion ===")
    solve_and_plot_2d()
