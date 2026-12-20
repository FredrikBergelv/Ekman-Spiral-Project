import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kv

## Physical parameters (adjust to your case)
f  = 1.0e-4     # Coriolis parameter [1/s]
Ug = 0.1        # Geostrophic velocity [m/s]
D  = 50.0       # Length scale used to make the stress dimensional [m]

# Extent
extent = 4

# Range of alpha
alphas = np.linspace(1e-10, extent, 1000)
alpha = alphas

# Argument at z = 0
X0 = 2 * (1 + 1j) * alpha

# Constant C
C = (1 + 1j) * f * Ug / (2 * alpha * kv(0, X0))

# Full solution at z = 0, scaled by D to get a kinematic stress [m^2/s^2]
tau0 = D * C * kv(1, X0)

# Ekman transport (complex): T = i * tau(z=0) / f   [m^2/s]
T = 1j * tau0 / f
T_real = np.real(T)
T_imag = np.imag(T)

# Phase angle of the stress in degrees (unaffected by the scaling)
phase = np.angle(tau0, deg=True)


# ---------- Figure 1: Surface angle ----------
plt.figure(figsize=(8, 5))

plt.plot(alpha, phase)

plt.suptitle(r"Surface Angle for Analytical Linear Model", fontsize=14)
plt.xlabel(r"Dimensionless height ratio, $\alpha$ [-]", fontsize=11)
plt.ylabel(r"Surface angle, $\theta$ [deg]", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

plt.hlines(45, min(alphas), max(alphas), color="black",
           linestyle='--', label="45° reference")

plt.legend(fontsize=11)
plt.ylim(0, 95)
plt.yticks([0, 15, 30, 45, 60, 75, 90])
plt.xticks(np.arange(0, extent + 0.5, 0.5))

plt.tight_layout()
plt.savefig("utan_extern_param.png", dpi=300)


# ---------- Figure 2: Ekman transport with units ----------
plt.figure(figsize=(8, 5))

plt.plot(alpha, T_real, label=r"$T_x$", color="C0")
plt.plot(alpha, T_imag, label="$T_y$", linestyle="--", color="C0")

plt.suptitle(r"Ekman Transport for Analytical Linear Model", fontsize=14)
plt.xlabel(r"Dimensionless height ratio, $\alpha$ [-]", fontsize=11)
plt.ylim(-100, 100)
plt.ylabel(r"Ekman transport, $T$ [m$^2$/s]", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

plt.xticks(np.arange(0, extent + 0.5, 0.5))
plt.legend(fontsize=11)

plt.tight_layout()
plt.savefig("ekman_transport_utan_extern_param.png", dpi=300)

plt.show()