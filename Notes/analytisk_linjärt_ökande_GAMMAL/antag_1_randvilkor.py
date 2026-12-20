
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kv, iv

# Parameters
f = 1.0
Ug = 1.0

# Extent
extent = 4

# Range of phi
phis = np.linspace(0.001, extent, 1000)
phi = phis

# Different epsilon values
eps_values = [1e-1, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15]


# Surface angle function
def surface_angle(phi):

    angles = []

    for eps in eps_values:

        X0 = 2 * (1 + 1j) * phi * np.sqrt(eps)
        XH = 2 * (1 + 1j) * phi * np.sqrt(eps + 1)

        C = -(1 + 1j) * f * Ug / (
            2 * phi * (
                iv(0, X0) * kv(1, XH)
                + kv(0, X0) * iv(1, XH)
            )
        )

        tau0 = C * np.sqrt(eps) * (
            iv(1, X0) * kv(1, XH)
            - kv(1, X0) * iv(1, XH)
        )

        angles.append(np.angle(tau0, deg=True))

    return angles


# Plot 1: Different epsilon values
plt.figure(figsize=(8, 5))

for eps in eps_values:

    X0 = 2 * (1 + 1j) * phi * np.sqrt(eps)
    XH = 2 * (1 + 1j) * phi * np.sqrt(eps + 1)

    C = -(1 + 1j) * f * Ug / (
        2 * phi * (
            iv(0, X0) * kv(1, XH)
            + kv(0, X0) * iv(1, XH)
        )
    )

    tau0 = C * np.sqrt(eps) * (
        iv(1, X0) * kv(1, XH)
        - kv(1, X0) * iv(1, XH)
    )

    phase = np.angle(tau0, deg=True)

    plt.plot(phi, phase, label=fr'$\epsilon={eps:.0e}$')


plt.suptitle(r"Surface Angle for Analytical Linear Model (with limit at $\tilde{z}=1$)", fontsize=14)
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
plt.savefig("antag_1_randvillkor.png", dpi=300)
plt.show()


