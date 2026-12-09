# Diffusion equation solvers

Numerical solutions of the 1-D and 2-D diffusion equation, compared with analytical results. Two plain Python scripts from a computational materials science course.

## Quick start

```bash
git clone https://github.com/akmal523/diffusion-equation-solvers
cd diffusion-equation-solvers
pip install -r requirements.txt
python src/1d_diffusion_fipy.py
python src/diffusion_analysis.py
```

`fipy` is needed only for `1d_diffusion_fipy.py`; `diffusion_analysis.py` needs numpy, scipy and matplotlib. Plots are saved as PNG files in the current folder.

## Methods

| Script | Problem | Method |
|--------|---------|--------|
| `1d_diffusion_fipy.py` | 1-D diffusion | Explicit finite volume (FiPy) |
| `diffusion_analysis.py` | 1-D diffusion | Error-function solution and Crank-Nicolson |
| `diffusion_analysis.py` | 2-D stationary (Laplace) | Implicit finite volume |

## Layout

```
src/        the two scripts
results/    RESULTS.txt (physics, boundary conditions, outputs)
diffusion_simulation.zip   archive of an earlier copy of the project
```

## License

No license file yet.
