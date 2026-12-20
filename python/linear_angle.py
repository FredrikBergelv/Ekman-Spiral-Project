import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kv, kve
from scipy.integrate import cumulative_trapezoid
from matplotlib.colors import to_rgb

## Physical parameters (adjust to your case)
f  = 1.0e-4     # Coriolis parameter [1/s]
Ug = 10        # Geostrophic velocity [m/s]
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
plt.xlabel(r"Dimensionless layer thickness, $\varphi_\text{lin}$ [-]", fontsize=11)
plt.ylabel(r"Surface angle, $\theta$ [deg]", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

plt.hlines(45, min(alphas), max(alphas), color="black",
           linestyle='--', label="45° reference")

plt.legend(fontsize=11)
plt.ylim(0, 95)
plt.yticks([0, 15, 30, 45, 60, 75, 90])
plt.xticks(np.arange(0, extent + 0.5, 0.5))

plt.tight_layout()
save_name = "linear_angle"
plt.savefig(f"plots/{save_name}.png", dpi=400)
plt.savefig(f"../Ekman-Spirals-with-Variable-Eddy-Viscosity-Article/Figures/{save_name}.png", dpi=400)


# ---------- Figure 2: Ekman transport with units ----------
plt.figure(figsize=(8, 5))

plt.plot(alpha, T_real, label=r"$T_x$", color="C0")
plt.plot(alpha, T_imag, label="$T_y$", linestyle="--", color="C0")

plt.suptitle(r"Ekman Transport for Analytical Linear Model", fontsize=14)
plt.xlabel(r"Dimensionless layer thickness, $\varphi_\text{lin}$ [-]", fontsize=11)
plt.ylim(-1000, 1000)
plt.ylabel(r"Ekman transport, $T$ [m$^2$/s]", fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)

plt.xticks(np.arange(0, extent + 0.5, 0.5))
plt.legend(fontsize=11)

plt.tight_layout()
save_name = "linear_transport"
plt.savefig(f"plots/{save_name}.png", dpi=400)
plt.savefig(f"../Ekman-Spirals-with-Variable-Eddy-Viscosity-Article/Figures/{save_name}.png", dpi=400)


# ---------- Figure 3: Momentum flux ----------
#%%
# ===============================
# LINEAR MODEL: helper functions
#   nu(z) = nu0 + k z,  U(0) = 0,  U -> Ug for z -> inf
#   alpha = sqrt(f nu0 / 2) / k  =>  nu0 = 2 (alpha k)^2 / f
#   X(z)   = 2 sqrt(i f nu(z)) / k           (X(0) = 2(1+i) alpha)
#   U(z)   = Ug [1 - K0(X) / K0(X0)]
#   tau(z) = k Ug X K1(X) / (2 K0(X0))
# Scaled Bessel functions kve = K * exp(X) avoid underflow for large |X|.
# ===============================

def lin_nu0(phi_lin, k, f):
    "nu0 that corresponds to the dimensionless layer thickness phi_lin (= alpha)"
    return 2 * (phi_lin * k)**2 / f

def lin_X(z, nu0, k, f):
    return 2 * np.sqrt(1j * f * (nu0 + k * z) + 0j) / k

def tau_lin(z, phi_lin, k, f, Ug):
    nu0 = lin_nu0(phi_lin, k, f)
    X0, Xz = lin_X(0.0, nu0, k, f), lin_X(z, nu0, k, f)
    return k * Ug * Xz * kve(1, Xz) / (2 * kve(0, X0)) * np.exp(X0 - Xz)

def U_lin(z, phi_lin, k, f, Ug):
    nu0 = lin_nu0(phi_lin, k, f)
    X0, Xz = lin_X(0.0, nu0, k, f), lin_X(z, nu0, k, f)
    return Ug * (1 - kve(0, Xz) / kve(0, X0) * np.exp(X0 - Xz))


#%%
# ===============================
# LINEAR MODEL: momentum flux
# ===============================

k_val_lin = 0.01                    # dnu/dz [m/s]
phis_lin = [0.5, 1.0, 1.5]          # phi_lin = alpha
zmax_lin = 2000.0                   # [m]
z_lin = np.linspace(0, zmax_lin, 2000)

fig, ax = plt.subplots(1, 1, figsize=(6, 5))

for j, phi in enumerate(phis_lin):
    tau_vals = tau_lin(z_lin, phi, k_val_lin, f, Ug)
    ax.plot(np.real(tau_vals), z_lin, c=f"C{j}", label=fr'$\varphi_\text{{lin}}={phi:.1f}$')
    ax.plot(np.imag(tau_vals), z_lin, '--', c=f"C{j}")

# h_Ek0 shading (bars in axes-fraction x, data y)
for j, phi in enumerate(phis_lin):
    nu0 = lin_nu0(phi, k_val_lin, f)
    hEk = np.sqrt(2 * nu0 / f)
    x0 = 0.80 + 0.06 * j
    ax.fill_between([x0, x0 + 0.04], 0, hEk, color=f"C{j}", alpha=0.5, ec="gray",
                    transform=ax.get_yaxis_transform())

ax.fill_between([], [], alpha=0.5, color='gray', ec="gray", label=r"$h_\text{EK0}$")
ax.plot([], [], 'k-',  label=r'$\tau_x$')
ax.plot([], [], 'k--', label=r'$\tau_y$')

ax.set_xlabel(r"Momentum flux, $\tau$ [m$^2$/s$^2$]", fontsize=11)
ax.set_ylabel(r"Height, $z$ [m]", fontsize=11)
ax.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
ax.set_ylim(0, zmax_lin)
ax.legend(loc="upper center", fontsize=11)
ax.grid(True, linestyle='--', alpha=0.6)

plt.suptitle(r"Momentum Flux for Linear Model", fontsize=14)
plt.tight_layout()
save_name = "linear_structure"
plt.savefig(f"plots/{save_name}.png", dpi=400)
plt.savefig(f"../Ekman-Spirals-with-Variable-Eddy-Viscosity-Article/Figures/{save_name}.png", dpi=400)


#%%
# ===============================
# LINEAR MODEL: wind turning angle (spiral)
# ===============================

fig, ax = plt.subplots(1, 1, figsize=(6, 5))

for j, phi in enumerate(phis_lin):
    nu0 = lin_nu0(phi, k_val_lin, f)
    hEk = np.sqrt(2 * nu0 / f)

    U = U_lin(z_lin, phi, k_val_lin, f, Ug)
    ang = np.angle(U, deg=True)
    ax.plot(ang[1:], z_lin[1:], c=f"C{j}", label=fr'$\varphi_\text{{lin}}={phi:.1f}$')

    # h_Ek0 shading
    x0 = 0.80 + 0.06 * j
    ax.fill_between([x0, x0 + 0.04], 0, hEk, color=f"C{j}", alpha=0.5, ec="gray",
                    transform=ax.get_yaxis_transform())

    # Classical single-layer Ekman reference (constant nu = nu0)
    U_theory = Ug * (1 - np.exp(-(1 + 1j) * z_lin / hEk))
    ang_theory = np.angle(U_theory, deg=True)
    color = np.array(to_rgb(f"C{j}")) * 0.5
    ax.plot(ang_theory[1:], z_lin[1:], c=color, linestyle="--", lw=2)

ax.fill_between([], [], alpha=0.5, color='gray', ec="gray", label=r"$h_\text{EK0}$")
ax.plot([], [], 'k--', lw=2, label='classical solution')

ax.set_xlabel(r"Wind direction [°]", fontsize=11)
ax.set_ylabel(r"Height, $z$ [m]", fontsize=11)
ax.set_ylim(0, zmax_lin)
ax.legend(loc="upper right", fontsize=11)
ax.grid(True, linestyle='--', alpha=0.6)

plt.suptitle(r"Spiral for Linear Model", fontsize=14)
plt.tight_layout()
save_name = "linear_angle_structure"
plt.savefig(f"plots/{save_name}.png", dpi=400)
plt.savefig(f"../Ekman-Spirals-with-Variable-Eddy-Viscosity-Article/Figures/{save_name}.png", dpi=400)
plt.show()
