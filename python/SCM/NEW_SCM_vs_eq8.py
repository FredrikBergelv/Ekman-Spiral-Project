"""
Created on Wed Nov 18 11:04:00 2026

@author: fredrik
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.integrate import solve_bvp

# ============================================================================
# PARAMETERS
# ============================================================================
SAVE = True
INFO = False

ZMAX = 2e3                    # How high should we go?
KAPPA = 0.399                 # The von Karman constant
OMEGA = 7.2921e-5             # Corilois parameter
NU_MIN = 1.51e-5              # Use molecular viscosity as lowest possible 
INCLUDE_TENDENCIES = False    # False: pure steady Ekman equation
                              # True : add the SCM's own unsteady + advection terms (see solve_ekman)
FIG_DIR = "SCM/scm_runs_figs"
os.makedirs(FIG_DIR, exist_ok=True)

def rms(a):
    "root-mean-square function"
    
    return np.sqrt(np.nanmean(np.abs(a)**2))


# ============================================================================
# 1) LOAD A RUN: everything on the time grid of diagvar.nc, heights above ground
# ============================================================================
def interp_time(field, t_in, t_out):
    "Interpolate (time, level) data from t_in to t_out (not if grids are equal)"
    if len(t_in) == len(t_out) and np.allclose(t_in, t_out):
        return field.astype(float)
    else:
        return np.array([np.interp(t_out, t_in, field[:, k]) for k in range(field.shape[1])]).T

def load_run_data(name):
    d = f'SCM/scm_runs/{name}/'
    dsin = xr.load_dataset(d + 'scm_in.nc',   decode_times=False)   # forcing from ERA5: ug, vg
    dsd  = xr.load_dataset(d + 'diagvar.nc',  decode_times=False)   # SCM diagnostics: tau, pbl_height
    dsp  = xr.load_dataset(d + 'progvar.nc',  decode_times=False)   # SCM prognostic: u, v
    t, t_p, t_in = (ds.time.data.astype(float) for ds in (dsd, dsp, dsin))
    
    # Make height cord , note that we have ororgraphY! 
    zh = dsd.height_h.data.astype(float)
    ground = zh[:, -1:]
    zh = zh - ground
    zf = interp_time(dsp.height_f.data, t_p, t) - ground
    zf = interp_time(dsp.height_f.data, t_p, t)  # Interp and new cord
    if zf[:, -1].min() < 0:
        raise ValueError("Lowest full level is below the ground: the height files use different references.")

    # Find vertical index whhich is a least over ZMAX
    k0 = np.nonzero(zf.mean(axis=0) >= ZMAX)[0][-1]

    # Build the complex vectors in right time, and vertical cord
    U   = (interp_time(dsp.u.data,  t_p,  t) + 1j*interp_time(dsp.v.data,  t_p,  t))[:, k0:]
    UG  = (interp_time(dsin.ug.data, t_in, t) + 1j*interp_time(dsin.vg.data, t_in, t))[:, k0:]
    TAU = (dsd.turb_flx_u.data + 1j*dsd.turb_flx_v.data).astype(complex)[:, k0:] / 1.225

    local_hour = ((t % 86400)/3600 + dsin.lon.isel(time=0).data/15) % 24
    day = (local_hour >= 6) & (local_hour < 18)
    
    return dict(name=name, zf=zf[:, k0:], zh=zh[:, k0:], U=U, UG=UG, TAU=TAU, day=day,
                H_ABL=dsd.pbl_height.data.astype(float), z0=dsd.rough_len_mom.mean().item(),
                f=2*OMEGA*np.sin(np.radians(dsin.lat.isel(time=0).data)))

# ============================================================================
# 2) EXTRACT MEAN PROFILES (day or night), and rotated axis
# ============================================================================
def mean_profiles(run, mask):
    rot = np.exp(-1j*np.angle(run['UG'][mask, 0]))[:, None]  # rotate to highest geostrphic wind
    U   = np.nanmean(run['U'][mask]   * rot, axis=0) 
    UG  = np.nanmean(run['UG'][mask]  * rot, axis=0)
    TAU = np.nanmean(run['TAU'][mask] * rot, axis=0)
    zf, zh = run['zf'][mask].mean(axis=0), run['zh'][mask].mean(axis=0)
    f = run['f']

    # Find gradient: shear is on the half levels (half level j lies between full levels j-1 and j)
    dU = (U[:-1] - U[1:]) / (zf[:-1] - zf[1:])
    shear = np.concatenate(([dU[0]], dU, [dU[-1]]))

    # eddy viscosity from the mean profiles: take real part
    nu = np.real(TAU*np.conj(shear)) / np.abs(shear)**2

    # how far is the SCM from the steady Ekman eq? Use eq. 8 !
    dtau = (TAU[:-1] - TAU[1:]) / (zh[:-1] - zh[1:])         # at the full levels
    resid = dtau - 1j*f*(U - UG)

    return dict(zf=zf, zh=zh, U=U, UG=UG, TAU=TAU, nu=nu, resid=resid, dtau=dtau,
                angle=np.degrees(np.angle(U[-1])),         # turning of the lowest wind level
                H_ABL=np.mean(run['H_ABL'][mask]))

# ============================================================================
# 3) VISCOSITY PROFILE (See Jonas notes)
#    z in [zw, z1]: nu = kappa*u*(z - zw + z0), zw = z1 - z0*(exp(kappa*u1/u*) - 1) (U = 0 at zw)
#    z > z1       : the SCM viscosity
# ============================================================================
def build_nu(p, z0):
    z1, u1 = p['zf'][-1], abs(p['U'][-1])            # lowest wind level and the speed there
    ustar = np.sqrt(abs(p['TAU'][-1]))              # friction velocity from the surface stress
    zw = z1 - z0*(np.exp(min(KAPPA*u1/ustar, 50)) - 1)
    nu_zw = KAPPA*ustar*z0
    line = lambda z: KAPPA*ustar*(z - zw + z0)

    ok = np.isfinite(p['nu']) & (p['zh'] > z1) # Mask of finite values above z1
    order = np.argsort(p['zh'][ok])
    z_up, nu_up = p['zh'][ok][order], np.clip(p['nu'][ok][order], NU_MIN, None)

    z_data  = np.concatenate(([zw, z1], z_up))
    nu_data = np.concatenate(([nu_zw, line(z1)], nu_up))

    def nu_profile(z): # combine profiles
        res = np.interp(np.asarray(z), z_data, nu_data, left=nu_zw, right=nu_data[-1])
        return res.item() if res.ndim == 0 else res
    nu_profile.zw, nu_profile.ustar = zw, ustar
    return nu_profile

# ============================================================================
# 4) EKMAN EQUATION as ONE first-order system:  U' = tau/nu,  tau' = i f (U - Ug(z)) [+ S(z)]
#    U(zw) = 0,  tau(top) = SCM stress at the top (about 0).  tau = nu dU/dz is the momentum flux.
#    S(z) = SCM residual (unsteady + advection + other terms), only used if INCLUDE_TENDENCIES.
# ============================================================================
def interp_c(z, z_desc, c_desc):
    "Interpolate a complex profile given on descending heights."
    zz = z_desc[::-1]
    return np.interp(z, zz, c_desc[::-1].real) + 1j*np.interp(z, zz, c_desc[::-1].imag)

def solve_ekman(p, nu_profile, f):
    zw, z_top = nu_profile.zw, p['zh'][0]
    Ug = lambda z: interp_c(z, p['zf'], p['UG'])
    S  = (lambda z: interp_c(z, p['zf'], p['resid'])) if INCLUDE_TENDENCIES else (lambda z: 0j*z)
    tau_top = p['TAU'][0]

    def fun(z, y):
        nu, ug, s = nu_profile(z), Ug(z), S(z)
        Ur, Ui, Pr, Pi = y
        return np.vstack([Pr/nu, Pi/nu,
                          -f*(Ui - ug.imag) + s.real,
                           f*(Ur - ug.real) + s.imag])

    def bc(ya, yb):
        return np.array([ya[0], ya[1], yb[2] - tau_top.real, yb[3] - tau_top.imag])

    z_mesh = np.linspace(zw, z_top, 400)
    U0, P0 = interp_c(z_mesh, p['zf'], p['U']), interp_c(z_mesh, p['zh'], p['TAU'])   # SCM as first guess
    y0 = np.vstack([U0.real, U0.imag, P0.real, P0.imag])
    sol = solve_bvp(fun, bc, z_mesh, y0, tol=1e-6, max_nodes=50000)
    if not sol.success:
        print(f"  [warning] BVP did not converge: {sol.message}")
    return sol

# ============================================================================
# 5) PLOT (same style as before): SCM in colour, Ekman in black
# ============================================================================
def plot_regime(run, p, nu_profile, sol, regime, color, angle_bool, equal_axis_bool,
                show_ABL_height, show_ek_height):
    nu_range, U_range, tau_range, z_range = (0, 15), (-1, 15), (-0.06, 0.3), (0, ZMAX)
    zw = nu_profile.zw
    z_ek = np.linspace(max(zw, 0), ZMAX, 300)
    Ur, Ui, Pr, Pi = sol.sol(z_ek)
    z1 = p['zf'][-1]
    angle_ek = np.degrees(np.arctan2(*sol.sol(z1)[[1, 0]]))

    fig, axs = plt.subplots(ncols=3, sharey=True, figsize=(10, 5))

    axs[0].plot(p['TAU'].real, p['zh'], color=color, label=r"$\tau_x$ SCM")
    axs[0].plot(p['TAU'].imag, p['zh'], color=color, ls='--', label=r"$\tau_y$ SCM")
    axs[0].plot(Pr, z_ek, color='k', label=r"$\tau_x$ eq. 8")
    axs[0].plot(Pi, z_ek, color='k', ls='--', label=r"$\tau_y$ eq. 8")
    axs[0].set_xlabel(r'Momentum flux, $\tau$ [m²/s²]', fontsize=11)
    axs[0].set_title('Turbulent momentum flux', fontsize=12)

    axs[1].plot(p['U'].real, p['zf'], color=color, label=r"$u$ SCM")
    axs[1].plot(p['U'].imag, p['zf'], color=color, ls='--', label=r"$v$ SCM")
    axs[1].plot(Ur, z_ek, color='k', label=r"$u$ eq. 8")
    axs[1].plot(Ui, z_ek, color='k', ls='--', label=r"$v$ eq. 8")
    axs[1].set_xlabel(r'Wind, $U$ [m/s]', fontsize=11)
    axs[1].set_title('Wind', fontsize=12)
    if angle_bool:
        axs[1].text(0.97, 0.03,
                    rf'$\theta_\text{{SCM}}$ = {p["angle"]:.1f}$^\circ$' + '\n'
                    rf'$\theta_\text{{eq. 8}}$ = {angle_ek:.1f}$^\circ$',
                    transform=axs[1].transAxes, ha='right', va='bottom', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.9))

    axs[2].plot(p['nu'], p['zh'], color=color, label='SCM')
    axs[2].plot(nu_profile(z_ek), z_ek, color='k', ls=':', label='Interpolated')
    axs[2].set_xlabel(r'Viscoity $\nu_{eddy}$, [m²/s]', fontsize=11)
    axs[2].set_title('Eddy kinematic viscosity', fontsize=12)

    if show_ABL_height:
        for ax in axs:
            ax.axhline(p['H_ABL'], color="black", label=r"$H_\text{BL}$" if ax is axs[2] else None)
    if show_ek_height:
        h_ek = np.sqrt(2*np.nanmax(p['nu'])/run['f'])
        for ax in axs:
            ax.axhline(h_ek, color="gray", label=r"$h_\text{Ek}$" if ax is axs[2] else None)

    axs[0].legend(fontsize=11)
    axs[1].legend(loc='upper left', fontsize=11)
    axs[2].legend(loc='upper right', fontsize=11)

    if equal_axis_bool:
        axs[0].set_xlim(tau_range); axs[1].set_xlim(U_range); axs[2].set_xlim(nu_range)
    axs[0].set_ylim(z_range if equal_axis_bool else (0, ZMAX))
    axs[0].set_yticks(np.arange(0, ZMAX + 1, 500))
    for ax in axs:
        ax.grid(True, linestyle='--', alpha=0.6)
    axs[0].set_ylabel(r'Height, $z$ [m]')

    plt.suptitle(f'{regime.capitalize()} Mean Profiles: {run["name"]}', fontsize=14)
    plt.tight_layout()
    path = f"{FIG_DIR}/{run['name']}_{regime}.png"
    if INCLUDE_TENDENCIES:
        path = f"{FIG_DIR}/{run['name']}_{regime}_corrected.png"
    
    if SAVE:
        plt.savefig(path, dpi=400)
        print(f"saved as {path}")
    return angle_ek

# ============================================================================
# 6) RUN ONE CASE
# ============================================================================
def scm_vs_ekman(name, color, day_or_night, angle_bool=True, equal_axis_bool=False,
                 show_ABL_height=False, show_ek_height=False):
    run = load_run_data(name)
    out = {}
    for regime in (['day', 'night'] if day_or_night == 'both' else [day_or_night]):
        mask = run['day'] if regime == 'day' else ~run['day']
        p = mean_profiles(run, mask)
        nu_profile = build_nu(p, run['z0'])
        sol = solve_ekman(p, nu_profile, run['f'])

        angle_ek = plot_regime(run, p, nu_profile, sol, regime, color, angle_bool, equal_axis_bool,
                               show_ABL_height, show_ek_height)

        # how far is eq. 8 from the SCM?
        zq = np.clip(p['zf'], nu_profile.zw, p['zh'][0])
        zqh = np.clip(p['zh'], nu_profile.zw, p['zh'][0])
        U_ek = sol.sol(zq)[0] + 1j*sol.sol(zq)[1]
        tau_ek = sol.sol(zqh)[2] + 1j*sol.sol(zqh)[3]
        dev_U = rms(U_ek - p['U']) / abs(p['UG'][0])
        dev_tau = rms(tau_ek - p['TAU']) / abs(p['TAU'][-1])
        steady = rms(p['resid']) / rms(run['f']*(p['U'] - p['UG']))   # 0 = SCM is in steady Ekman balance
        out[regime] = dict(z0=run['z0'], zw=nu_profile.zw, ustar=nu_profile.ustar, dev_U=dev_U,
                           dev_tau=dev_tau, theta_scm=p['angle'], theta_ek=angle_ek, steady=steady)
        if INFO:
            print(f"  {regime}: z0 = {run['z0']:.3f} m, zw = {nu_profile.zw:.1f} m, u* = {nu_profile.ustar:.3f} m/s | "
                  f"dev_U = {dev_U:.3f}, dev_tau = {dev_tau:.3f} | angle SCM = {p['angle']:.1f}, eq.8 = {angle_ek:.1f} | "
                  f"|residual| / |Coriolis term| = {steady:.2f}")
    return out

# ============================================================================
# RUN
# ============================================================================
if __name__ == "__main__":
    run_names = [("smooth", "day", True),
                 ("slightly_smooth", "day", True),
                 ("normal", "day", True),
                 ("rough", "day", True)]

    summary = []
    for i, (name, time, axis) in enumerate(run_names):
        out = scm_vs_ekman(name, f"C{i}", time, equal_axis_bool=axis)
        summary.append((name, out[time]))
    
    if INFO:
        print("\n" + "=" * 96)
        print(f"{'run':16s} {'z0 [m]':>8s} {'zw [m]':>7s} {'u*':>6s} {'dev_U':>7s} {'dev_tau':>8s} "
              f"{  'rel_err_ang':>10s}  ")
        for name, r in summary:
            angscm = r['theta_scm']
            angeq8 = r['theta_ek']
            
            rel_err = (angscm- angeq8) / angscm
            print(f"{name:16s} {r['z0']:8.3f} {r['zw']:7.1f} {r['ustar']:6.3f} {r['dev_U']:7.3f} "
                  f"{r['dev_tau']:8.3f}   {rel_err:.3f} ")
