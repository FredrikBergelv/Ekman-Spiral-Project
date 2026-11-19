
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kv

## Parameters
f = 1.0
Ug = 1.0

# Extent
extent = 4

# Range of phi
phis = np.linspace(0.001, extent, 1000)
phi = phis

# Different epsilon values
eps_values = [1e-1, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15]


# Calculate tau at z = 0
plt.figure(figsize=(8, 5))

for eps in eps_values:

    # Argument at z = 0
    X0 = 2 * (1 + 1j) * phi * np.sqrt(eps)

    # Constant C
    C = (1 + 1j) * f * Ug / (2 * phi * kv(0, X0))

    # Full solution at z = 0
    tau0 = C * np.sqrt(eps) * kv(1, X0)

    # Phase angle in degrees
    phase = np.angle(tau0, deg=True)

    plt.plot(phi, phase, label=fr'$\epsilon={eps:.0e}$')


plt.suptitle(r"Surface Angle for Analytical Linear Model (with limit at $\tilde{z}=\infty$)", fontsize=14)
plt.xlabel(r"Dimensionless layer thickness, $\varphi_\text{BL}$ [-]",fontsize=11)
plt.ylabel(r"Surface angle, $\theta$ [deg]",fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

plt.hlines(45, min(phis), max(phis), color="black",
           linestyle='--', label="45° reference")

plt.legend(fontsize=11)

plt.ylim(0, 95)
plt.yticks([0, 15, 30, 45, 60, 75, 90])
plt.xticks(np.arange(0, extent + 0.5, 0.5))

plt.tight_layout()
plt.savefig("antag_infty_randvillkor.png", dpi=300)
plt.show()