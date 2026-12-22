"""
SCM vs. three Ekman models (all use the height-weighted mean Ug as reference):
  1) numerical Ekman equation on the SCM's own grid (SCM viscosity, "eq. 8")
  2) analytical LINEAR eddy-viscosity model  nu(z) = nu0 + k*z
  3) analytical CONSTANT eddy-viscosity model (classical Ekman spiral)
Prints a LaTeX table with the mean square errors of tau, wind and surface angle.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.special import kve

# ============================================================================
# PARAMETERS
# ============================================================================
SAVE = True
INFO = True

ZMAX = 2e3                    # How high should we go?
Z_UG = 1e3                    # Only used if mean_profiles is called with ug_mode="height" (<= ZMAX)
OMEGA = 7.2921e-5             # Earth's rotation rate
RHO = 1.225                   # kg/m3, turb_flx is divided by this to get kinematic stress (check the units!)
NU_MIN = 1.51e-5              # molecular viscosity as lowest possible value
SHEAR_THRESH = 1e-4           # s^-1, where the mean shear is smaller nu is set to NU_MIN
INCLUDE_TENDENCIES = False    # False: pure steady Ekman equation (eq. 8 model)
LIN_TOL = 0.10                # linear region: max |nu_SCM - (nu0 + k z)| <= LIN_TOL * max(nu_SCM in region)
LIN_MIN_PTS = 4               # minimum number of half levels (incl. ground) in the linear region
CONST_NU_MODE = "mean_abl"    # constant viscosity: "mean_abl" = mean of SCM nu from ground to H_ABL,
                              #                     "max" = max of SCM nu, "ground" = SCM nu at the ground
FIG_PATH = "../Ekman-Spirals-with-Variable-Eddy-Viscosity-Article/Figures"
os.makedirs(FIG_PATH, exist_ok=True)

if Z_UG > ZMAX:
    raise ValueError("Z_UG must be <= ZMAX, otherwise the geostrophic wind is outside the loaded profile.")
if CONST_NU_MODE not in ("mean_abl", "max", "ground"):
    raise ValueError('CONST_NU_MODE must be "mean_abl", "max" or "ground".')

def rms(a):
    "root-mean-square function"
    return np.sqrt(np.nanmean(np.abs(a)**2))

def mse(a, b):
    "mean square error between two (complex) profiles"
    return np.nanmean(np.abs(a - b)**2)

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
        print(f"{name}: ground offset = {ground.mean():.2f} m, lowest full level = {zf[:, -1].mean():.1f} m, z0 = {dsd.rough_len_mom.mean().item():.3e}m")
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
#    ug_mode = "mean"  : height-weighted mean of Ug from ground to ZMAX  (used for ALL models)
#    ug_mode = "height": Ug at the fixed height Z_UG                     (not used any more)
# ============================================================================
def mean_profiles(run, mask, ug_mode="mean"):
    zf_t, zh_t = run['zf'][mask], run['zh'][mask]
    if ug_mode == "mean":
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
# 4) FIT nu(z) = nu0 + k z NEAR THE GROUND
#    nu0 = SCM viscosity on the half level closest to the ground.
#    k   = least-squares slope of a line forced through (z=0, nu0).
#    The linear region is grown upward from the ground, level by level, as long as the SCM viscosity
#    stays within LIN_TOL of the line. It never extends past the viscosity maximum.
# ============================================================================
def fit_linear_viscosity(p):
    z  = p['zh'][::-1]                 # ascending: z[0] = ground = 0
    nu = p['nu'][::-1]
    nu0 = nu[0]
    n_max = int(np.argmax(nu)) + 1     # do not go beyond the viscosity peak
    n_max = max(n_max, LIN_MIN_PTS)

    best_n = LIN_MIN_PTS
    for n in range(LIN_MIN_PTS, n_max + 1):
        zz, nn = z[:n], nu[:n]
        k = np.sum((nn - nu0)*zz) / np.sum(zz**2)
        dev = np.max(np.abs(nn - (nu0 + k*zz))) / np.max(nn)
        if dev > LIN_TOL:
            break
        best_n = n

    zz, nn = z[:best_n], nu[:best_n]
    k = np.sum((nn - nu0)*zz) / np.sum(zz**2)
    if k <= 0:                         # the model needs a positive slope
        print("  WARNING: fitted dnu/dz <= 0, using a tiny positive slope instead")
        k = 1e-6
    return dict(nu0=nu0, k=k, z_end=zz[-1], n=best_n)

# ============================================================================
# 5) ANALYTICAL LINEAR MODEL
#    d/dz(nu dU/dz) = i f (U - Ug),  nu = nu0 + k z,  U(0) = 0,  U -> Ug for z -> inf
#    X(z)  = 2 sqrt(i f nu(z)) / k
#    U(z)   = Ug [1 - K0(X(z)) / K0(X(0))]
#    tau(z) = k Ug X(z) K1(X(z)) / (2 K0(X(0)))
#    (scaled Bessel functions kve = K*exp(X) are used to avoid underflow for large |X|)
# ============================================================================
def linear_model(z_U, z_tau, nu0, k, f, Ug):
    def X(z):
        return 2*np.sqrt(1j*f*(nu0 + k*z) + 0j) / k
    X0 = X(0.0)
    K0_0 = kve(0, X0)
    Xu, Xt = X(z_U), X(z_tau)
    U   = Ug * (1 - kve(0, Xu)/K0_0 * np.exp(X0 - Xu))
    tau = k * Ug * Xt * kve(1, Xt)/(2*K0_0) * np.exp(X0 - Xt)
    return U, tau

# ============================================================================
# 6) ANALYTICAL CONSTANT-VISCOSITY MODEL (classical Ekman spiral)
#    nu = const,  h_Ek = sqrt(2 nu / f)
#    U(z)   = Ug [1 - exp(-(1+i) z / h_Ek)]
#    tau(z) = nu Ug (1+i)/h_Ek exp(-(1+i) z / h_Ek)
# ============================================================================
def constant_viscosity(p):
    "Choose the constant viscosity from the SCM viscosity profile (see CONST_NU_MODE)"
    z  = p['zh'][::-1]                 # ascending, z[0] = ground
    nu = p['nu'][::-1]
    if CONST_NU_MODE == "ground":
        return nu[0]
    if CONST_NU_MODE == "max":
        return np.max(nu)
    sel = z <= p['H_ABL']
    if sel.sum() < 2:
        sel[:2] = True
    zz, nn = z[sel], nu[sel]
    return np.sum(0.5*(nn[1:] + nn[:-1])*np.diff(zz)) / (zz[-1] - zz[0])   # trapezoidal mean

def constant_model(z_U, z_tau, nu, f, Ug):
    h = np.sqrt(2*nu/f)
    U   = Ug * (1 - np.exp(-(1 + 1j)*z_U/h))
    tau = nu * Ug * (1 + 1j)/h * np.exp(-(1 + 1j)*z_tau/h)
    return U, tau

# ============================================================================
# 7) PLOT (same style as before): SCM in colour, model in black
# ============================================================================
def plot_model(run, p, model_key, model_label, U_m, tau_m, regime, color, angle_bool, equal_axis_bool,
               show_ABL_height, show_ek_height, nu_overlay=None):
    """nu_overlay: None, or dict with 'func' (nu(z)) / 'label' / optional 'z_end' for a linear fit"""
    nu_range, U_range, tau_range, z_range = (0, 16), (-1, 15), (-0.15, 0.4), (0, ZMAX)
    angle_m = np.degrees(np.angle(U_m[-1]))
    if model_key=="constant":
        angle_m = 45

    fig, axs = plt.subplots(ncols=3, sharey=True, figsize=(10, 5))

    axs[0].plot(p['TAU'].real, p['zh'], color=color, label=r"$\tau_x$ SCM")
    axs[0].plot(p['TAU'].imag, p['zh'], color=color, ls='--', label=r"$\tau_y$ SCM")
    axs[0].plot(tau_m.real, p['zh'], color='k', label=rf"$\tau_x$ {model_label}")
    axs[0].plot(tau_m.imag, p['zh'], color='k', ls='--', label=rf"$\tau_y$ {model_label}")
    axs[0].set_xlabel(r'Momentum flux, $\tau$ [m²/s²]', fontsize=11)
    axs[0].set_title('Turbulent momentum flux', fontsize=12)

    axs[1].plot(p['U'].real, p['zf'], color=color, label=r"$u$ SCM")
    axs[1].plot(p['U'].imag, p['zf'], color=color, ls='--', label=r"$v$ SCM")
    axs[1].plot(U_m.real, p['zf'], color='k', label=rf"$u$ {model_label}")
    axs[1].plot(U_m.imag, p['zf'], color='k', ls='--', label=rf"$v$ {model_label}")
    axs[1].set_xlabel(r'Wind, $U$ [m/s]', fontsize=11)
    axs[1].set_title('Wind', fontsize=12)
    if angle_bool:
        axs[1].text(0.97, 0.03,
                    rf'$\theta_\text{{SCM}}$ = {p["angle"]:.1f}$^\circ$' + '\n'
                    rf'$\theta_\text{{{model_key}}}$ = {angle_m:.1f}$^\circ$',
                    transform=axs[1].transAxes, ha='right', va='bottom', fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.9))

    axs[2].plot(p['nu'], p['zh'], color=color, label='SCM')
    if nu_overlay is not None:
        z_line = np.linspace(0, ZMAX, 400)
        nu_line = nu_overlay['func'](z_line)
        z_end = nu_overlay.get('z_end', ZMAX)
        in_fit = z_line <= z_end
        axs[2].plot(nu_line[in_fit], z_line[in_fit], color='k', lw=2, label=nu_overlay['label'])
        if (~in_fit).any():
            axs[2].plot(nu_line[~in_fit], z_line[~in_fit], color='k', ls=':', lw=1)
    axs[2].set_xlabel(r'Viscoity $\nu_{eddy}$, [m²/s]', fontsize=11)
    axs[2].set_title('Eddy kinematic viscosity', fontsize=12)

    if show_ABL_height:
        for ax in axs:
            ax.axhline(p['H_ABL'], color="black", label=r"$H_\text{BL}$" if ax is axs[2] else None)
    if show_ek_height:
        h_ek = np.sqrt(2*np.nanmax(p['nu'])/run['f'])
        for ax in axs:
            ax.axhline(h_ek, color="gray", label=r"$h_\text{Ek}$" if ax is axs[2] else None)

    axs[0].legend(fontsize=9)
    axs[1].legend(loc='upper left', fontsize=9)
    axs[2].legend(loc='upper right', fontsize=8)

    if equal_axis_bool:
        axs[0].set_xlim(tau_range); axs[1].set_xlim(U_range); axs[2].set_xlim(nu_range)
    axs[0].set_ylim(z_range if equal_axis_bool else (0, ZMAX))
    axs[0].set_yticks(np.arange(0, ZMAX + 1, 500))
    for ax in axs:
        ax.grid(True, linestyle='--', alpha=0.6)
    axs[0].set_ylabel(r'Height, $z$ [m]')

    plt.suptitle(f'{regime.capitalize()} Mean Profiles, {model_label}: {run["name"]}', fontsize=14)
    plt.tight_layout()
    if SAVE:
        save_name = f"{model_key}_{run['name']}_{regime}"
        plt.savefig(f"../Ekman-Spirals-with-Variable-Eddy-Viscosity-Article/Figures/{save_name}.png", dpi=400)
        print(f"saved as {save_name}.png")
    #plt.show()
    return angle_m

def rel_rmse(model, scm, norm):
    "RMS error of a complex profile, normalised by a reference magnitude, in percent"
    return 100 * rms(model - scm) / norm

# ============================================================================
# 8) RUN ONE CASE: all three models, same reference Ug (height-weighted mean)
# ============================================================================
def scm_vs_models(name, color, day_or_night, angle_bool=True, equal_axis_bool=False,
                  show_ABL_height=False, show_ek_height=False):
    run = load_run_data(name)
    f = run['f']
    print("f=",f)
    out = {}
    for regime in (['day', 'night'] if day_or_night == 'both' else [day_or_night]):
        mask = run['day'] if regime == 'day' else ~run['day']
        p = mean_profiles(run, mask, "mean")             # same reference Ug for all three models
        Ug = p['Ug_ref']
        res = {}

        def errors(U_m, tau_m, ang):
            return dict(theta=ang,
                        dtheta=ang - p['angle'],
                        err_tau=rel_rmse(tau_m, p['TAU'], abs(p['TAU'][-1])),
                        err_U=rel_rmse(U_m, p['U'], abs(Ug)))

        # ---- 1) continuous Ekman equation (eq. 8) with the SCM viscosity ----
        U_ek, tau_ek = solve_ekman(p, f)
        ang = plot_model(run, p, "eq8", "eq. 8", U_ek, tau_ek, regime, color, angle_bool,
                         equal_axis_bool, show_ABL_height, show_ek_height)
        res['eq8'] = errors(U_ek, tau_ek, ang)

        # ---- 2) linear model ----
        lin = fit_linear_viscosity(p)
        print(f"  {name} ({regime}) linear viscosity regime: from z = 0.0 m (ground) to z = {lin['z_end']:.1f} m "
              f"({lin['n']} half levels) | nu0 = {lin['nu0']:.3f} m2/s, dnu/dz = {lin['k']:.5f} m/s | "
              f"Ug(mean) = {abs(Ug):.2f} m/s")
        U_lm, tau_lm = linear_model(p['zf'], p['zh'], lin['nu0'], lin['k'], f, Ug)
        ang = plot_model(run, p, "linear", "linear model", U_lm, tau_lm, regime, color, angle_bool,
                         equal_axis_bool, show_ABL_height, show_ek_height,
                         nu_overlay=dict(func=lambda z: lin['nu0'] + lin['k']*z, z_end=lin['z_end'],
                                         label="linear fit"))#label=rf"linear fit ($\nu_0$={lin['nu0']:.2f}, $d\nu/dz$={lin['k']:.4f})"))
        res['linear'] = errors(U_lm, tau_lm, ang)

        # ---- 3) constant viscosity ----
        nu_c = constant_viscosity(p)
        print(f"  {name} ({regime}) constant viscosity ({CONST_NU_MODE}): nu = {nu_c:.3f} m2/s, "
              f"h_Ek = {np.sqrt(2*nu_c/f):.1f} m")
        U_cm, tau_cm = constant_model(p['zf'], p['zh'], nu_c, f, Ug)
        ang = plot_model(run, p, "constant", "constant viscosity", U_cm, tau_cm, regime, color, angle_bool,
                         equal_axis_bool, show_ABL_height, show_ek_height,
                         nu_overlay=dict(func=lambda z: np.full_like(z, nu_c),
                                         label=rf"constant ($\nu$={nu_c:.2f})"))
        res['constant'] = errors(U_cm, tau_cm, ang)

        out[regime] = dict(z0=run['z0'], ustar=p['ustar'], theta_scm=p['angle'], models=res)

        if INFO:
            for key, r in res.items():
                print(f"  {regime} [{key}]: tau err = {r['err_tau']:.1f} %, U err = {r['err_U']:.1f} %, "
                      f"theta = {r['theta']:.1f} (SCM {p['angle']:.1f}), dtheta = {r['dtheta']:+.1f}")
    return out

# ============================================================================
# 9) LATEX TABLE (SCM first, then the three models)
# ============================================================================
def latex_table(summary):
    labels = dict(eq8="Continuous Ekman eq.", constant="Constant viscosity", linear="Linear viscosity")
    lines = [r"\begin{table}[H]", r"\centering",
             r"\caption{Comparison between the SCM and the three Ekman models. The surface angle $\theta$ is given "
             r"together with its difference to the SCM, $\Delta\theta=\theta_\text{model}-\theta_\text{SCM}$. The errors "
             r"of the momentum flux $\tau$ and the wind $U$ are root-mean-square errors over all levels, given in percent "
             r"of the SCM surface stress and of the geostrophic wind, respectively.}",
             r"\label{tab:errors}",
             r"\begin{tabular}{llcccc}", r"\toprule",
             r"Run & Model & $\theta$ [$^\circ$] & $\Delta\theta$ [$^\circ$] & Error in $\tau$ [\%] & Error in $U$ [\%] \\",
             r"\midrule"]
    for name, r in summary:
        run_txt = name.replace("_", r"\_")
        lines.append(rf"{run_txt} & SCM & {r['theta_scm']:.1f} & -- & -- & -- \\")
        for key in ("eq8", "constant", "linear"):
            m = r['models'][key]
            lines.append(f" & {labels[key]} & {m['theta']:.1f} & {m['dtheta']:+.1f} & "
                         f"{m['err_tau']:.1f} & {m['err_U']:.1f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)

# ============================================================================
# RUN  (choose the SCM runs here)
# ============================================================================
if __name__ == "__main__":
    run_names = [("smooth", "day", True),
                 ("normal", "day", True),
                 ("rough", "day", True)]

    summary = []
    for i, (name, time, axis) in enumerate(run_names):
        out = scm_vs_models(name, f"C{i}", time, equal_axis_bool=axis)
        summary.append((name, out[time]))

    print("\n" + "=" * 80)
    print("% Requires \\usepackage{booktabs}")
    print(latex_table(summary))
