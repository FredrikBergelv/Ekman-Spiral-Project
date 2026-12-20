"""
SCM vs. numerical Ekman equation on the SCM's own grid (SCM viscosity).
Reference geostrophic wind (rotation + normalisation): mean over all heights (UG_MODE = "mean")
or at a fixed height (UG_MODE = "height").
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr

# ============================================================================
# PARAMETERS
# ============================================================================
SAVE = True
INFO = True

ZMAX = 2e3                    # How high should we go?
UG_MODE = "mean"              # "mean": height-weighted mean of Ug from ground to ZMAX
                              # "height": Ug at the fixed height Z_UG
Z_UG = 1e3                    # Height [m above ground] used if UG_MODE == "height" (must be <= ZMAX)
OMEGA = 7.2921e-5             # Earth's rotation rate
RHO = 1.225                   # kg/m3, turb_flx is divided by this to get kinematic stress (check the units!)
NU_MIN = 1.51e-5              # molecular viscosity as lowest possible value
SHEAR_THRESH = 1e-4           # s^-1, where the mean shear is smaller nu is set to NU_MIN
INCLUDE_TENDENCIES = False    # False: pure steady Ekman equation
                              # True : add the SCM's own unsteady + advection terms (see solve_ekman)
FIG_DIR = "SCM/scm_runs_figs"
os.makedirs(FIG_DIR, exist_ok=True)

if UG_MODE not in ("mean", "height"):
    raise ValueError('UG_MODE must be "mean" or "height".')
if UG_MODE == "height" and Z_UG > ZMAX:
    raise ValueError("Z_UG must be <= ZMAX, otherwise the geostrophic wind is outside the loaded profile.")

UG_LABEL = "mean" if UG_MODE == "mean" else f"z={Z_UG:.0f}\\,\\mathrm{{m}}"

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
    return np.array([np.interp(t_out, t_in, field[:, k]) for k in range(field.shape[1])]).T

def load_run_data(name):
    d = f'SCM/scm_runs/{name}/'
    dsin = xr.load_dataset(d + 'scm_in.nc',  decode_times=False)   # forcing from ERA5: ug, vg
    dsd  = xr.load_dataset(d + 'diagvar.nc', decode_times=False)   # SCM diagnostics: tau, pbl_height
    dsp  = xr.load_dataset(d + 'progvar.nc', decode_times=False)   # SCM prognostic: u, v
    t, t_p, t_in = (ds.time.data.astype(float) for ds in (dsd, dsp, dsin))

    # Heights relative to the ground. The SCM files give heights above sea level (orography ~20 m);
    # the lowest HALF level is the ground (z = 0, where the surface stress acts).
    zh = dsd.height_h.data.astype(float)
    ground = zh[:, -1:]
    zh = zh - ground
    zf = interp_time(dsp.height_f.data, t_p, t) - ground      # the lowest FULL level is about 10 m up
    if zf[:, -1].min() < 0:
        raise ValueError("Lowest full level is below the ground: the height files use different references.")

    k0 = np.nonzero(zf.mean(axis=0) >= ZMAX)[0][-1]           # one common cut index (half level k0 is above full level k0)

    U   = (interp_time(dsp.u.data,  t_p,  t) + 1j*interp_time(dsp.v.data,  t_p,  t))[:, k0:]
    UG  = (interp_time(dsin.ug.data, t_in, t) + 1j*interp_time(dsin.vg.data, t_in, t))[:, k0:]
    TAU = (dsd.turb_flx_u.data + 1j*dsd.turb_flx_v.data).astype(complex)[:, k0:] / RHO
    TEND = None                                                # SCM physics tendency, only used as a units check
    if 'tend_u_wind_p' in dsd:
        TEND = (dsd.tend_u_wind_p.data + 1j*dsd.tend_v_wind_p.data).astype(complex)[:, k0:]

    local_hour = ((t % 86400)/3600 + dsin.lon.isel(time=0).data/15) % 24
    day = (local_hour >= 6) & (local_hour < 18)

    if INFO:
        print(f"{name}: ground offset = {ground.mean():.2f} m, lowest full level = {zf[:, -1].mean():.1f} m")
    return dict(name=name, zf=zf[:, k0:], zh=zh[:, k0:], U=U, UG=UG, TAU=TAU, TEND=TEND, day=day,
                H_ABL=dsd.pbl_height.data.astype(float), z0=dsd.rough_len_mom.mean().item(),
                f=2*OMEGA*np.sin(np.radians(dsin.lat.isel(time=0).data)))

def value_at_height(field, zf, z_target):
    "Interpolate a (time, level) field to the height z_target at every time step (levels ordered top -> ground)"
    return np.array([np.interp(z_target, zf[i, ::-1], field[i, ::-1].real)
                     + 1j*np.interp(z_target, zf[i, ::-1], field[i, ::-1].imag)
                     for i in range(field.shape[0])])

def layer_mean(field, zh):
    "Height-weighted mean over all full levels (weights = layer thickness between half levels), per time step"
    dzt = zh[:, :-1] - zh[:, 1:]
    return np.sum(field*dzt, axis=1) / np.sum(dzt, axis=1)

# ============================================================================
# 2) MEAN PROFILES (day or night), rotated so that the reference Ug points along +x
# ============================================================================
def mean_profiles(run, mask):
    zf_t, zh_t = run['zf'][mask], run['zh'][mask]
    if UG_MODE == "mean":
        UG_ref_t = layer_mean(run['UG'][mask], zh_t)                # height-weighted mean Ug, every time step
    else:
        UG_ref_t = value_at_height(run['UG'][mask], zf_t, Z_UG)     # Ug at Z_UG, every time step
    rot = np.exp(-1j*np.angle(UG_ref_t))[:, None]

    U   = np.nanmean(run['U'][mask]   * rot, axis=0)
    UG  = np.nanmean(run['UG'][mask]  * rot, axis=0)
    TAU = np.nanmean(run['TAU'][mask] * rot, axis=0)
    Ug_ref = np.nanmean(UG_ref_t * rot[:, 0])                       # mean rotated reference Ug (real, along +x)
    zf, zh = zf_t.mean(axis=0), zh_t.mean(axis=0)
    f = run['f']

    # Shear on the half levels. Half level j lies between full levels j-1 and j.
    # The ground (last half level) lies between the lowest full level and the ground, where U = 0.
    U_ext, z_ext = np.append(U, 0.0), np.append(zf, 0.0)
    dU = (U_ext[:-1] - U_ext[1:]) / (z_ext[:-1] - z_ext[1:])        # half levels 1 ... ground
    shear = np.concatenate(([dU[0]], dU))                          # the top half level copies its neighbour

    # Eddy viscosity of the SCM on EVERY half level, from tau = nu * dU/dz (projection of tau on the shear)
    nu = np.real(TAU*np.conj(shear)) / np.abs(shear)**2
    nu = np.where(np.abs(shear) > SHEAR_THRESH, nu, NU_MIN)
    nu = np.clip(nu, NU_MIN, None)
    tau_model = nu * shear                                         # stress that is exactly consistent with nu and U

    # Residual of the steady Ekman equation: dtau/dz - i f (U - Ug), on the full levels
    dz = zh[:-1] - zh[1:]
    resid = (tau_model[:-1] - tau_model[1:])/dz - 1j*f*(U - UG)

    out = dict(zf=zf, zh=zh, dz=dz, U=U, UG=UG, Ug_ref=Ug_ref, TAU=TAU, nu=nu, tau_model=tau_model,
               resid=resid, angle=np.degrees(np.angle(U[-1])), H_ABL=np.mean(run['H_ABL'][mask]),
               ustar=np.sqrt(abs(TAU[-1])), nu_ground=nu[-1])
    if run['TEND'] is not None:                                    # units check against the SCM's own tendency
        tend = np.nanmean(run['TEND'][mask]*rot, axis=0)
        dtau_scm = (TAU[:-1] - TAU[1:])/dz
        out['tend_check'] = rms(dtau_scm - tend)/rms(tend)
    return out

# ============================================================================
# 3) THE EKMAN EQUATION ON THE SCM'S OWN GRID (no interpolation, no log law)
#    tau_j = nu_j (U_{j-1} - U_j)/(z_{j-1} - z_j)  at the half levels, with U = 0 at the ground,
#    (tau_j - tau_{j+1}) / dz_j = i f (U_j - Ug_j) [+ S_j]  at the full levels,
#    tau = SCM stress at the top.  This is a linear system for U.
# ============================================================================
def solve_ekman(p, f):
    zf, nu, dz = p['zf'], p['nu'], p['dz']
    nf = len(zf)
    z_ext = np.append(zf, 0.0)
    c = nu[1:] / (z_ext[:-1] - z_ext[1:])          # c[m]: "conductance" of half level m+1
    S = p['resid'] if INCLUDE_TENDENCIES else np.zeros(nf, complex)
    tau_top = p['tau_model'][0]

    A = np.zeros((nf, nf), complex)
    b = np.zeros(nf, complex)
    for j in range(nf):
        if j == 0:
            b[j] -= tau_top/dz[j]                  # known stress at the top
        else:
            A[j, j-1] += c[j-1]/dz[j]              # tau_j / dz
            A[j, j]   -= c[j-1]/dz[j]
        A[j, j] -= c[j]/dz[j]                      # - tau_{j+1} / dz  (U = 0 below the lowest level)
        if j < nf - 1:
            A[j, j+1] += c[j]/dz[j]
        A[j, j] -= 1j*f
        b[j] += -1j*f*p['UG'][j] + S[j]
    U = np.linalg.solve(A, b)

    tau = np.empty(nf + 1, complex)                # stress on the half levels
    tau[0] = tau_top
    tau[1:] = c * (np.append(U, 0.0)[:-1] - np.append(U, 0.0)[1:])
    return U, tau

# ============================================================================
# 4) PLOT (same style as before): SCM in colour, Ekman in black
# ============================================================================
def plot_regime(run, p, U_ek, tau_ek, regime, color, angle_bool, equal_axis_bool,
                show_ABL_height, show_ek_height):
    nu_range, U_range, tau_range, z_range = (0, 15), (-1, 15), (-0.06, 0.3), (0, ZMAX)
    angle_ek = np.degrees(np.angle(U_ek[-1]))

    fig, axs = plt.subplots(ncols=3, sharey=True, figsize=(10, 5))

    axs[0].plot(p['TAU'].real, p['zh'], color=color, label=r"$\tau_x$ SCM")
    axs[0].plot(p['TAU'].imag, p['zh'], color=color, ls='--', label=r"$\tau_y$ SCM")
    axs[0].plot(tau_ek.real, p['zh'], color='k', label=r"$\tau_x$ eq. 8")
    axs[0].plot(tau_ek.imag, p['zh'], color='k', ls='--', label=r"$\tau_y$ eq. 8")
    axs[0].set_xlabel(r'Momentum flux, $\tau$ [m²/s²]', fontsize=11)
    axs[0].set_title('Turbulent momentum flux', fontsize=12)

    axs[1].plot(p['U'].real, p['zf'], color=color, label=r"$u$ SCM")
    axs[1].plot(p['U'].imag, p['zf'], color=color, ls='--', label=r"$v$ SCM")
    axs[1].plot(U_ek.real, p['zf'], color='k', label=r"$u$ eq. 8")
    axs[1].plot(U_ek.imag, p['zf'], color='k', ls='--', label=r"$v$ eq. 8")
    axs[1].set_xlabel(r'Wind, $U$ [m/s]', fontsize=11)
    axs[1].set_title('Wind', fontsize=12)
    if angle_bool:
        axs[1].text(0.97, 0.03,
                    rf'$\theta_\text{{SCM}}$ = {p["angle"]:.1f}$^\circ$' + '\n'
                    rf'$\theta_\text{{eq. 8}}$ = {angle_ek:.1f}$^\circ$',
                    transform=axs[1].transAxes, ha='right', va='bottom', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.9))

    axs[2].plot(p['nu'], p['zh'], color=color, label='SCM (used in eq. 8)')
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
    if SAVE:
        path = f"{FIG_DIR}/{run['name']}_{regime}.png"
        if INCLUDE_TENDENCIES:
            path = f"{FIG_DIR}/{run['name']}_{regime}_corrected.png"
        plt.savefig(path, dpi=400)
        print(f"saved as {path}")
    return angle_ek

# ============================================================================
# 5) RUN ONE CASE
# ============================================================================
def scm_vs_ekman(name, color, day_or_night, angle_bool=True, equal_axis_bool=False,
                 show_ABL_height=False, show_ek_height=False):
    run = load_run_data(name)
    out = {}
    for regime in (['day', 'night'] if day_or_night == 'both' else [day_or_night]):
        mask = run['day'] if regime == 'day' else ~run['day']
        p = mean_profiles(run, mask)
        U_ek, tau_ek = solve_ekman(p, run['f'])
        angle_ek = plot_regime(run, p, U_ek, tau_ek, regime, color, angle_bool, equal_axis_bool,
                               show_ABL_height, show_ek_height)

        Ug = p['Ug_ref']
        ug_txt = "mean over all heights" if UG_MODE == "mean" else f"z = {Z_UG:.0f} m"
        dev_U = rms(U_ek - p['U']) / abs(Ug)
        dev_tau = rms(tau_ek - p['TAU']) / abs(p['TAU'][-1])
        steady = rms(p['resid']) / rms(run['f']*(p['U'] - p['UG']))   # 0 = SCM is in steady Ekman balance
        out[regime] = dict(z0=run['z0'], ustar=p['ustar'], nu_ground=p['nu_ground'], dev_U=dev_U,
                           dev_tau=dev_tau, theta_scm=p['angle'], theta_ek=angle_ek, steady=steady)
        if INFO:
            print(f"  {regime}: z0 = {run['z0']:.3f} m, u* = {p['ustar']:.3f} m/s, nu(ground) = {p['nu_ground']:.3f} m2/s, "
                  f"Ug ({ug_txt}) = {abs(Ug):.2f} m/s | "
                  f"dev_U = {dev_U:.3f}, dev_tau = {dev_tau:.3f} | angle SCM = {p['angle']:.1f}, eq.8 = {angle_ek:.1f} | "
                  f"|residual| / |Coriolis term| = {steady:.2f}")
            if 'tend_check' in p:
                print(f"  units check: |dtau/dz - tend_u_wind_p| / |tend_u_wind_p| = {p['tend_check']:.2f} (small = units OK)")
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
        print(f"{'run':16s} {'z0 [m]':>8s} {'nu_gr':>7s} {'u*':>6s} {'dev_U':>7s} {'dev_tau':>8s} "
              f"{'rel_err_ang':>12s}")
        for name, r in summary:
            rel_err = (r['theta_scm'] - r['theta_ek']) / r['theta_scm']
            print(f"{name:16s} {r['z0']:8.3f} {r['nu_ground']:7.3f} {r['ustar']:6.3f} {r['dev_U']:7.3f} "
                  f"{r['dev_tau']:8.3f} {rel_err:12.3f}")