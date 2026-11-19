"""
Created on Wed Nov  4 21:12:49 2026

@author: fredrik
"""

import numpy as np
from scipy.integrate import solve_bvp
import matplotlib.pyplot as plt

# -------------------------
# PARAMETERS
# -------------------------
u0 = 10.0
f = 1e-4
phi = 1.2                                   # fixed dimensionless layer thickness
epsilons = np.logspace(-1, -5, 20)         # large -> small (the previous solution is the next guess)

def nu_parabolic(z, eps):
    return 4*z*(1 - z) + eps

# -------------------------
# SOLVER: tau'' = i*kappa^2*tau on z in [0, 1], z = 0 is the surface
# -------------------------
def solve_profile(phi, eps, prev_sol):
    def fun(z, Y):
        taux, taupx, tauy, taupy = Y
        nu = nu_parabolic(z, eps)
        return np.vstack([taupx, -2*phi**2*tauy/nu, taupy, 2*phi**2*taux/nu])

    def bc(Y0, Y1):
        return np.array([Y1[0], Y1[2], Y0[1], Y0[3] + f*u0])   # tau(1)=0, tau'(0) = -i f u0

    if prev_sol is not None:
        z0, Y0 = prev_sol.x, prev_sol.y
    else:
        z0 = np.linspace(0, 1, 300)
        nu_mid = nu_parabolic(0.5, eps)
        h = np.sqrt(2*nu_mid/f)
        e = np.exp(-z0/h)
        Y0 = np.vstack([ (nu_mid*u0/h)*e*np.cos(z0/h),
                         (nu_mid*u0/h**2)*e*(-np.cos(z0/h) - np.sin(z0/h)),
                        -(nu_mid*u0/h)*e*np.sin(z0/h),
                         (nu_mid*u0/h**2)*e*(-np.sin(z0/h) + np.cos(z0/h))])
    return solve_bvp(fun, bc, z0, Y0, tol=1e-6, max_nodes=200000)

# -------------------------
# RUN: surface angle = arg(tau(z=0)) for each epsilon
# -------------------------
angles = []
prev = None
for eps in epsilons:
    sol = solve_profile(phi, eps, prev)
    taux0, tauy0 = sol.y[0][0], sol.y[2][0]          # index 0 = z = 0
    angles.append(np.degrees(np.arctan2(tauy0, taux0)))
    prev = sol
    print(f"eps = {eps:.0e}   angle = {angles[-1]:6.2f} deg   converged: {sol.success}")

smooth = [7.718e-04, 18.1]
slightly_smooth = [2.487e-03, 22.6]
normal = [9.240e-03, 25.9]
rough = [1.840e-02, 27.8]

# -------------------------
# PLOT
# -------------------------
plt.figure(figsize=(5, 4))
plt.plot(epsilons, angles, label="numerical parabolic model", c="black")
plt.scatter(smooth[0], smooth[1], label=r"SCM lowest $z_0$")
plt.scatter(slightly_smooth[0], slightly_smooth[1], label=r"SCM low $z_0$")
plt.scatter(normal[0], normal[1], label=r"SCM normal $z_0$")
plt.scatter(rough[0], rough[1], label=r"SCM high $z_0$")

plt.xscale('log')
plt.xlabel(r'Minimum viscosity/ maximum viscosity, $\epsilon$ [-]')
plt.ylabel(r'Surface angle, $\theta$ [deg]')
plt.title(rf'$\varphi_{{BL}}={phi}$')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.legend()
plt.savefig("SCM/fig14_varying_eps.png")
plt.show()