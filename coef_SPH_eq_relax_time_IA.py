import os, glob, json, sys
import numpy as np
import matplotlib.pyplot as plt
from math import factorial
from numpy.polynomial.hermite_e import hermeval
from scipy.special import erfinv

# usage: python3 coef_SPH_eq_relax_time.py /home/alf/Shamrock/build/_to_trash/3D_box_PBC_gauss/ 64
base_folder = sys.argv[1] if len(sys.argv) > 1 else "./"
lz_target   = int(sys.argv[2]) if len(sys.argv) > 2 else 64
modes = [2, 4, 6, 8, 10]            # even modes only: odd c_n vanish by symmetry z -> -z

results = []                        # (t0 in orbits, array of c_n)
for relax_folder in glob.glob(os.path.join(base_folder, f"relax_*T_lz_{lz_target}")):
    # positions at t0 do not depend on the (velocity) perturbation: any eps_* folder will do
    candidates = sorted(glob.glob(os.path.join(relax_folder, "eps_*", "analysis", "profiles_00000.npz")))
    if not candidates:
        print(f"skip {relax_folder}: no perturbation run yet")
        continue
    with open(os.path.join(os.path.dirname(candidates[0]), "run_info.json"), "r") as f:
        run_info = json.load(f)
    H, T = run_info["H"], run_info["T"]
    zeta = np.load(candidates[0])["z"] / H
    c_n = np.array([hermeval(zeta, [0] * m + [1]).mean() / factorial(m) for m in modes])
    results.append((run_info["t0"] / T, c_n))

# t0 = 0: the stretch-mapped gaussian, computed directly (each layer holds the same number of particles)
nl = lz_target // 2
zeta_grid = np.sqrt(2) * erfinv((np.arange(-nl, nl) + 0.5) / nl)
c_n_grid  = np.array([hermeval(zeta_grid, [0] * m + [1]).mean() / factorial(m) for m in modes])
results.append((0.0, c_n_grid))

results.sort(key=lambda r: r[0])
t_relax = np.array([r[0] for r in results])
C       = np.array([r[1] for r in results])          # shape [run, mode]

fig, ax = plt.subplots()
for j, m in enumerate(modes):
    ax.plot(t_relax, np.sqrt(factorial(m)) * C[:, j], "o-", label=rf"$\sqrt{{{m}!}}\,c_{{{m}}}$")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel(r"relaxation time $t_0/T$ (orbits)")
ax.set_ylabel(r"$\sqrt{n!}\;c_n(t_0)$")
ax.set_title(f"Hermite decomposition of the initial state, lz = {lz_target}")
ax.legend()
fig.savefig(os.path.join(base_folder, f"c_n_vs_relaxation_lz{lz_target}.png"), dpi=200)
plt.show()
