"""
Created on Mon Oct 12 18:53:30 2026

@author: fredrik
"""
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy.integrate import solve_bvp

scm_run_name = "ctrl"

def scm_vs_ekman(scm_run_name, color, day_or_night, 
                 angle_bool=False, equal_axis_bool=False, print_transport=False, 
                 show_ABL_height=False, show_ek_height=False):
    
    nu_range = (0, 15)
    U_range = (-1, 15)
    tau_range = (-0.06, 0.3)
    z_range = (0, 2e3)
    
    ZMAX = 2e3
    RUNDIR = f'SCM/scm_runs/{scm_run_name}/'
    
    # ============================================================================
    # Finding the SCM/ERA5 profiles and turbulent viscosity
    # ============================================================================
    
    #This is the ERA5 data saved in 15 min intervalls
    dsin = xr.load_dataset(RUNDIR + 'scm_in.nc', decode_times=False)
    
    # Thiis is the SCM data that has new variables (such as tau)
    dsd  = xr.load_dataset(RUNDIR + 'diagvar.nc', decode_times=False)
    dsp = xr.load_dataset(RUNDIR + 'progvar.nc', decode_times=False)
    
    # Rougness length
    z0 = dsd.rough_len_mom.mean().item()

    # Get the time scales
    TIME_SEC_DIAG  = dsd.time.data.astype(float)
    NT = dsd.sizes['time'] # Number of timesteps
    
    # The data is in both half and full levels
    zfull = dsp.height_f.data
    Zhalf = dsd.height_h.data
    
    # The idx for the height limit
    izfull0 = np.nonzero(zfull.mean(axis=0) >= ZMAX)[0][-1]
    iZhalf0 = np.nonzero(Zhalf.mean(axis=0) >= ZMAX)[0][-1]
    
    # Extract the data on the height limit in 
    U = dsp.u.data[:, izfull0:]
    V = dsp.v.data[:, izfull0:]
    Zfull = dsp.height_f.data[:, izfull0:]
    
    # The idx of the ABL heght 
    H_ABL = dsd.pbl_height.data
    
    UG = np.broadcast_to(U[:, 0:1], U.shape).copy() # use the U at the top
    VG = np.broadcast_to(V[:, 0:1], V.shape).copy()
    
    TAU_U = dsd.turb_flx_u.data[:, iZhalf0:]
    TAU_V = dsd.turb_flx_v.data[:, iZhalf0:]
    Zhalf = Zhalf[:, iZhalf0:]


    # Time-mean height of each level, used as the y-axis when plotting
    Z_SCM_AVG = Zfull.mean(axis=0)
    Z_SCM_AVG_half = Zhalf.mean(axis=0)
    
    F_CORIOLIS = 2*2*np.pi/(24*60**2) * np.sin(np.radians(dsin.lat.isel(time=0).data))
    
    # Extract the shear from the full levels, and interpolate in time
    dU_dz_full = np.gradient(U, axis=-1) / np.gradient(Zfull, axis=-1)
    dV_dz_full = np.gradient(V, axis=-1) / np.gradient(Zfull, axis=-1)
    dU_dz = np.array([np.interp(Zhalf[it], Zfull[it][::-1], dU_dz_full[it][::-1]) for it in range(NT)])
    dV_dz = np.array([np.interp(Zhalf[it], Zfull[it][::-1], dV_dz_full[it][::-1]) for it in range(NT)])
    
    # Eddy kinematic viscosity through least-squares
    NU_EDDY = (TAU_U * dU_dz + TAU_V * dV_dz) / (dU_dz**2 + dV_dz**2+1e-12)
    h_ek = np.sqrt(2*np.max(NU_EDDY)/F_CORIOLIS)
    
    #Find local time and use that to find Day and Night masks
    HOUR_OF_DAY = (TIME_SEC_DIAG % 86400) / 3600.0
    LOCAL_HOUR = (HOUR_OF_DAY + dsin.lon.isel(time=0).data / 15.0) % 24
    DAY_MASK = (LOCAL_HOUR >= 6) & (LOCAL_HOUR < 18)
    NIGHT_MASK = ~DAY_MASK
    
    def mean_profiles(mask):
        """"
        Extract the profiles for plotting:
        """
        
        # Use geostropic wind of the lowest level(higest up)
        ug_ref = UG[mask, -1]
        vg_ref = VG[mask, -1]
        
        H_ABL_mean = np.mean(H_ABL[mask])
        
        # Rotate the profiles along the x-axis 
        theta_g = np.arctan2(vg_ref, ug_ref)
        c = np.cos(theta_g)[:, None]
        s = np.sin(theta_g)[:, None]
    
        U_rot = U[mask, :] * c + V[mask, :] * s
        V_rot = -U[mask, :] * s + V[mask, :] * c
        UG_rot = UG[mask, :] * c + VG[mask, :] * s
        VG_rot = -UG[mask, :] * s + VG[mask, :] * c
        TAU_U_rot = TAU_U[mask, :] * c + TAU_V[mask, :] * s
        TAU_V_rot = -TAU_U[mask, :] * s + TAU_V[mask, :] * c
    
        #Take the time mean 
        u_mean = np.nanmean(U_rot, axis=0)
        v_mean = np.nanmean(V_rot, axis=0)
        ug_mean = np.nanmean(UG_rot, axis=0)
        vg_mean = np.nanmean(VG_rot, axis=0)
        tau_u_mean = np.nanmean(TAU_U_rot, axis=0)
        tau_v_mean = np.nanmean(TAU_V_rot, axis=0)
        
        # Extract the turning angle
        # SCM turning angle at the lowest level 
        i_ref = np.argmin(np.abs(Z_SCM_AVG))
        z_angle_scm = Z_SCM_AVG[i_ref]
        
        angle_deg = np.degrees(np.arctan2(v_mean[i_ref], u_mean[i_ref]))
    
        return dict(tau_u=tau_u_mean, tau_v=tau_v_mean, u=u_mean, v=v_mean, ug=ug_mean, vg=vg_mean,
                    nu=np.nanmean(NU_EDDY[mask, :], axis=0), z_angle=z_angle_scm, angle=angle_deg, 
                    vg_rot=ug_mean[-1], H_ABL=H_ABL_mean, H_ek=h_ek)
    
    profiles = {'day': mean_profiles(DAY_MASK), 'night': mean_profiles(NIGHT_MASK)}
    
    
    # ============================================================================
    # Interpolate nu(z) from the SCM profile to the surface
    # ============================================================================
    
    
    def interp_nu_surf(z_arr, SCM, z_sfc=0.0):
        """
        nu(z) = kappa * sqrt(tau1) * (z - zw + z0) for zw <= z <= z1  (linear increase),
        where z1, u1, tau1 are the SCM values closest to the ground and
        zw = z1 - z0*(exp(kappa*u1/sqrt(tau1)) - 1) is the level where U is assumed zero.
        Above z1 the SCM viscosity is used (linear interpolation in z).
        Below zw nu is held constant at nu(zw) = kappa*u*·z0.
        z_sfc: height of the ground in the coordinates of Z_SCM_AVG (0 if heights are above ground).
        """
        kappa_VK = 0.399
    
        # --- SCM values closest to the ground ---
        i1 = np.argmin(Z_SCM_AVG)
        z1 = Z_SCM_AVG[i1] - z_sfc                                  # height of the lowest wind level
        u1 = np.hypot(SCM['u'][i1], SCM['v'][i1])                   # wind speed there
        tau1 = np.hypot(SCM['tau_u'][-1], SCM['tau_v'][-1])         # stress at the lowest half level
        u_star = np.sqrt(tau1)                                      # friction velocity from the SCM stress
    
        # --- level where the velocity is assumed zero ---
        expo = min(kappa_VK * u1 / u_star, 50.0)                    # guard against overflow
        zw = z1 - z0 * (np.exp(expo) - 1.0)
        nu_zw = kappa_VK * u_star * z0                              # nu at zw
    
        def nu_line(z):
            return kappa_VK * u_star * (z - zw + z0)                # kappa*u*(z0 + z), z measured from zw
    
        # --- SCM viscosity above z1 ---
        z = np.asarray(z_arr) - z_sfc
        nu_mean = np.asarray(SCM['nu'])
        valid = np.isfinite(z) & (z > z1) & np.isfinite(nu_mean)
        order = np.argsort(z[valid])
        z_up = z[valid][order]
        nu_up = np.clip(nu_mean[valid], 1.506e-5, None)[order]
    
        # line from zw up to z1, then the SCM data (continuous at z1 by construction)
        z_data = np.concatenate(([zw, z1], z_up))
        nu_data = np.concatenate(([nu_zw, nu_line(z1)], nu_up))
    
        def nu_profile(z_query):
            zq = np.asarray(z_query)
            res = np.interp(zq - z_sfc, z_data, nu_data, left=nu_zw, right=nu_data[-1])
            return res.item() if res.ndim == 0 else res
    
        nu_profile.zw, nu_profile.z1, nu_profile.u_star = zw, z1, u_star
    
        # diagnostics: how well does the line match the SCM viscosity near z1?
        nu_scm_z1 = np.interp(z1, z_up, nu_up) if len(z_up) else np.nan
        print(f"u* = {u_star:.3f} m/s, z1 = {z1:.1f} m, u1 = {u1:.2f} m/s, zw = {zw:.2f} m | "
              f"nu(zw) = {nu_zw:.3e}, nu_line(z1) = {nu_line(z1):.3f}, SCM nu near z1 = {nu_scm_z1:.3f} m2/s")
        return nu_profile
    
    # ============================================================================
    # Analytical Ekman solution using the SCM nu(z)
    # ============================================================================
    ZTOP_EKMAN = ZMAX
    N_MESH = 300
    
    def tau_ode(z, y, nu_profile, f):
        "Define a coupled first order ODE for tau(z)"
        nu = nu_profile(z)
        kappa2 = f / nu
        taur, taur_p, taui, taui_p = y
        return np.vstack([taur_p, -kappa2 * taui, taui_p, kappa2 * taur])
    
    def tau_bc(y_surf, y_inf, f, Ug):
        taur0, taur_p0, taui0, taui_p0 = y_surf
        taurL, taur_pL, tauiL, taui_pL = y_inf
        return np.array([
            taur_p0 - f * Ug.imag,
            taui_p0 + f * Ug.real,
            taurL,
            tauiL,
        ])
    
    def velocity_ode(z, y, nu_profile, f, Ug):
        "Define a coupled first order ODE for U(z)"
        nu = nu_profile(z)
        Ur, Ui, Pr, Pi = y
        dUr = Pr / nu
        dUi = Pi / nu
        dPr = -f * (Ui - Ug.imag)
        dPi =  f * (Ur - Ug.real)
        return np.vstack([dUr, dUi, dPr, dPi])
    
    def velocity_bc(y_surf, y_inf, Ug):
        Ur0, Ui0, Pr0, Pi0 = y_surf
        UrL, UiL, PrL, PiL = y_inf
        return np.array([
            Ur0,
            Ui0,
            UrL - Ug.real,
            UiL - Ug.imag,
        ])
    
    def solve_ekman(scm, f=F_CORIOLIS, z_top=ZTOP_EKMAN, n_mesh=N_MESH):
        "Solve the analytical Ekman profles from the nu(z)"
        
        # extract the 
        nu_profile = interp_nu_surf(Z_SCM_AVG_half, scm)
        Ug = complex(scm['ug'][0], scm['vg'][0])
    
        z_mesh = np.linspace(0, z_top, n_mesh)
    
        # Intial guess
        y0_tau = np.zeros((4, z_mesh.size))
        
        # Solve th e
        sol_tau = solve_bvp(
            lambda z, y: tau_ode(z, y, nu_profile, f),
            lambda ya, yb: tau_bc(ya, yb, f, Ug),
            z_mesh, y0_tau, max_nodes=20000, tol=1e-6)
        if not sol_tau.success:
            print(f'BVP (tau) did not converge! {sol_tau.message}')
    
        # Make linear guess
        Ur_guess = Ug.real * (z_mesh / z_top)
        Ui_guess = Ug.imag * (z_mesh / z_top)
        y0_vel = np.vstack([Ur_guess, Ui_guess, np.zeros_like(z_mesh), np.zeros_like(z_mesh)])
        sol_vel = solve_bvp(
            lambda z, y: velocity_ode(z, y, nu_profile, f, Ug),
            lambda ya, yb: velocity_bc(ya, yb, Ug),
            z_mesh, y0_vel, max_nodes=20000, tol=1e-6)
        if not sol_vel.success:
            print(f'BVP (U) did not converge: {sol_vel.message}')
    
        # Surface stress angle
        taur0, _, taui0, _ = sol_tau.sol(0.0)
        angle_tau_deg = np.degrees(np.arctan2(taui0, taur0))
    
        return dict(nu_profile=nu_profile, Ug=Ug, sol_tau=sol_tau, sol_vel=sol_vel, angle_tau=angle_tau_deg)
    
    ekman = {regime: solve_ekman(profiles[regime]) for regime in ['day', 'night']}
    # ============================================================================
    # z0, epsilon and the deviation between eq. 8 and the SCM
    # ============================================================================
    results = {}
    zz = np.linspace(0, ZMAX, 2000)
    rms = lambda a: np.sqrt(np.nanmean(a**2))
    regimes_here = ['day', 'night'] if day_or_night == 'both' else [day_or_night]
    
    for regime in regimes_here:
        SCM, ek = profiles[regime], ekman[regime]
        nu = SCM['nu']
        nu_eq8 = ek['nu_profile'](zz)                       # profile used in the BVP
        nu_z0 = ek['nu_profile'](z0)                        # eq. 8 value at the surface (anchor)

        # lowest valid SCM level above the ground (z > 0, finite nu)
        valid = np.isfinite(nu) & (Z_SCM_AVG_half > 0)
        i_low = np.where(valid)[0][np.argmin(Z_SCM_AVG_half[valid])]
        z_low, nu_low = Z_SCM_AVG_half[i_low], nu[i_low]

        nu_max_scm = np.nanmax(nu)
        nu_max_eq8 = nu_eq8.max()

        eps_eq8 = nu_z0 / nu_max_eq8                        # surface anchor / max, eq. 8
        eps_scm = nu_low / nu_max_scm                       # lowest SCM level / max, SCM
        eps_scm_vs_eq8 = nu_z0 / nu_low                     # eq. 8 anchor / SCM lowest level

        # deviation between eq. 8 and the SCM
        Ur, Ui = ek['sol_vel'].sol(np.clip(Z_SCM_AVG, 0, ZMAX))[[0, 1]]
        taur, taui = ek['sol_tau'].sol(np.clip(Z_SCM_AVG_half, 0, ZMAX))[[0, 2]]
        dev_U = rms(np.hypot(Ur - SCM['u'], Ui - SCM['v'])) / abs(ek['Ug'])
        dev_tau = rms(np.hypot(taur - SCM['tau_u'], taui - SCM['tau_v'])) / np.hypot(SCM['tau_u'][-1], SCM['tau_v'][-1])
        u_r, v_r = ek['sol_vel'].sol(SCM['z_angle'])[[0, 1]]
        d_angle = SCM['angle'] - np.degrees(np.arctan2(v_r, u_r))

        results[regime] = dict(z0=z0, nu_z0=nu_z0, nu_low=nu_low, z_low=z_low,
                               nu_max=nu_max_scm,
                               eps_eq8=eps_eq8, eps_scm=eps_scm, eps_scm_vs_eq8=eps_scm_vs_eq8,
                               dev_U=dev_U, dev_tau=dev_tau, d_angle=d_angle)

        print(f"\n{scm_run_name} - {regime}")
        print(f"  z0 = {z0:.4e} m   nu_eq8(z0) = {nu_z0:.3e} m2/s")
        print(f"  lowest SCM level: z = {z_low:.1f} m   nu_SCM = {nu_low:.3e} m2/s")
        print(f"  nu_max: SCM = {nu_max_scm:.3f}, eq.8 = {nu_max_eq8:.3f} m2/s")
        print(f"  eps_eq8        = nu_eq8(z0) / nu_max     = {eps_eq8:.3e}")
        print(f"  eps_scm        = nu_SCM(lowest) / nu_max = {eps_scm:.3e}")
        print(f"  eps_scm_vs_eq8 = nu_eq8(z0) / nu_SCM(lowest) = {eps_scm_vs_eq8:.3f}")
        print(f"  deviation eq.8 vs SCM:  wind = {dev_U:.3f},  stress = {dev_tau:.3f},  "
              f"angle diff = {d_angle:.1f} deg")
    
    
    # ============================================================================
    # Ekman transport T = int_0^ZMAX (U - Ug) dz   (complex: real = x, imag = y)
    # x is along Vg, y is across Vg (rotated frame)
    # ============================================================================
    trapz = getattr(np, 'trapezoid', None) or np.trapz
    
    def ekman_transport(SCM, ek, regime):
        Ug = ek['Ug']
        f = F_CORIOLIS
    
        # --- SCM: integrate the mean profiles, with U = 0 assumed at z = 0 ---
        z_up = np.concatenate(([0.0], Z_SCM_AVG[::-1]))                       # ascending heights
        u_up = np.concatenate(([0.0], SCM['u'][::-1]))
        v_up = np.concatenate(([0.0], SCM['v'][::-1]))
        T_scm = complex(trapz(u_up - Ug.real, z_up), trapz(v_up - Ug.imag, z_up)) / 1000
    
        # --- Ekman solution: integrate the BVP solution on a fine grid ---
        zz = np.linspace(0, ZMAX, 4000)
        Ur, Ui, _, _ = ek['sol_vel'].sol(zz)
        T_ek = complex(trapz(Ur - Ug.real, zz), trapz(Ui - Ug.imag, zz)) / 1000
    
        # --- Check with T = i*tau(0)/f ---
        tau0_ek = complex(*ek['sol_tau'].sol(0.0)[[0, 2]])
        tau0_scm = complex(SCM['tau_u'][-1], SCM['tau_v'][-1])                # lowest half level = surface
        
        T_ek_tau = 1j * tau0_ek / f /1000
        T_scm_tau = 1j * tau0_scm / f /1000
    
        print(f"\n{scm_run_name} — {regime}")
        print("Ekman transport T [m²/s 10⁻³]")
        print("-" * 68)
        print(f"{'Domain':<30} {'Tx':>10} {'Ty':>10} {'|T|':>10}")
        print("-" * 68)
        
        #print(f"{'SCM: U - Ug integral':<30} "
              #f"{T_scm.real:10.1f} {T_scm.imag:10.1f} {abs(T_scm):10.1f}")
        
        #print(f"{'Ekman: U - Ug integral':<30} "
              #f"{T_ek.real:10.1f} {T_ek.imag:10.1f} {abs(T_ek):10.1f}")
        
        print(f"{'SCM':<30} "
              f"{T_scm_tau.real:10.1f} {T_scm_tau.imag:10.1f} {abs(T_scm_tau):10.1f}")
        
        print(f"{'Ekman':<30} "
              f"{T_ek_tau.real:10.1f} {T_ek_tau.imag:10.1f} {abs(T_ek_tau):10.1f}")
        
        print("-" * 68)


        return T_scm, T_ek
    
    
        
    
    # =========================================================
    # PLOTTING
    # =========================================================
    Z_PLOT_EK = np.linspace(0, ZMAX, 300)
    
    def plot_regime(regime, color):
        
        # Extract SCM data
        SCM = profiles[regime]
        # Extract analytical data
        ek = ekman[regime]
        
        if print_transport: 
            ekman_transport(SCM, ek, regime)
        
        taur_ek, _, taui_ek, _ = ek['sol_tau'].sol(Z_PLOT_EK)
        Ur_ek, Ui_ek, _, _     = ek['sol_vel'].sol(Z_PLOT_EK)
        # Compare SCM and Ekman turning angles at the same height
        z_ref = SCM['z_angle']
        u_ek_ref = np.interp(z_ref, Z_PLOT_EK, Ur_ek)
        v_ek_ref = np.interp(z_ref, Z_PLOT_EK, Ui_ek)
        angle_ek_ref = np.degrees(np.arctan2(v_ek_ref, u_ek_ref))
    
        fig, axs = plt.subplots(ncols=3, sharey=True, figsize=(10, 5))
        #print("|tau(0)|=",np.sqrt(np.hypot(SCM['tau_u'][-1], SCM['tau_v'][-1])))   # u* in m/s   
        
        # Turbulent momentum flux: SCM solid, Ekman dashed
        axs[0].plot(SCM['tau_u'], Z_SCM_AVG_half, color=color, label=r"$\tau_x$ SCM")
        axs[0].plot(SCM['tau_v'], Z_SCM_AVG_half, color=color, ls='--', label=r"$\tau_y$ SCM")
        axs[0].plot(taur_ek, Z_PLOT_EK, color='k', label=r"$\tau_x$ eq. 8")
        axs[0].plot(taui_ek, Z_PLOT_EK, color='k', ls='--', label=r"$\tau_y$ eq. 8")
        axs[0].set_xlabel(r'Momentum flux, $\tau$ [m²/s²]', fontsize=11)
        axs[0].set_title('Turbulent momentum flux', fontsize=12)
        axs[0].legend(fontsize=11)
    
        # Wind: SCM solid, Ekman dashed
        axs[1].plot(SCM['u'], Z_SCM_AVG, color=color, label=r"$u$ SCM")
        axs[1].plot(SCM['v'], Z_SCM_AVG, color=color, ls='--', label=r"$v$ SCM")
        axs[1].plot(Ur_ek, Z_PLOT_EK, color='k', label=r"$u$ eq. 8")
        axs[1].plot(Ui_ek, Z_PLOT_EK, color='k', ls='--', label=r"$v$ eq. 8")
        axs[1].set_xlabel(r'Wind, $U$ [m/s]', fontsize=11)
        axs[1].set_title('Wind', fontsize=12)
        axs[1].legend(loc='upper left', fontsize=11)
    
        if angle_bool:
            axs[1].text(
                0.97, 0.03,
                rf'$\theta_\text{{SCM}}$ = {SCM["angle"]:.1f}$^\circ$' 
                + f'\n' rf'$\theta_\text{{eq. 8}}$ = {angle_ek_ref:.1f}$^\circ$',
                transform=axs[1].transAxes, ha='right', va='bottom', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray', alpha=0.9)
                )
    
        # Eddy viscosity (SCM only - this is the input used to build the Ekman solution)
        axs[2].plot(SCM['nu'], Z_SCM_AVG_half, color=color, label='SCM')
        axs[2].plot(ek['nu_profile'](Z_PLOT_EK), Z_PLOT_EK, color='k', ls=':', label='Interpolated/extrapolated')
        axs[2].set_xlabel(r'Viscoity $\nu_{eddy}$, [m²/s]', fontsize=11)
        axs[2].set_title('Eddy kinematic viscosity', fontsize=12)
        axs[2].legend(loc="upper right", fontsize=11)
        
        # Make pretty
        if equal_axis_bool:            
            axs[0].set_xlim(tau_range)
            axs[1].set_xlim(U_range)
            axs[2].set_xlim(nu_range)
            axs[0].set_ylim(z_range)
            axs[0].set_yticks(np.arange(0, z_range[1]+1, 500))
        else:
            axs[0].set_ylim(0, ZMAX)
            axs[0].set_yticks(np.arange(0, ZMAX+1, 500))
            
        if show_ABL_height == True:
            for ax in axs:
                ax.axhline(SCM["H_ABL"], color="black", label=r"$H_\tet{BL}$")
                
        if show_ek_height == True:
            for ax in axs:
                ax.axhline(SCM["H_ek"], color="black", label=r"$h_\tet{Ek}$")
        
        for ax in axs:
            ax.grid(True, linestyle='--', alpha=0.6)
    
        axs[0].set_ylabel(r'Height, $z$ [m]')
    
        plt.suptitle(f'{regime.capitalize()} Mean Profiles: {scm_run_name}', fontsize=14)
        plt.tight_layout()
        plt.savefig(f"SCM/scm_runs_figs/{scm_run_name}.png", dpi=400)
        
        if not print_transport: 
            print(f"saved as SCM/scm_runs_figs/{scm_run_name}_{regime}.png")

        #plt.show()
    
    if day_or_night == "day":
        plot_regime('day',  color)
    if day_or_night == "night":
        plot_regime('night', color)
    if day_or_night == "both":
        plot_regime('day',  color)
        plot_regime('night',  color)
    
    return results

#################################################################################
# THE ACTUAL RUNNING OF THE FILES
###############################################################################

run_names = [("smooth", "day", True),
             ("slightly_smooth", "day", True),
             ("normal", "day", True),
             ("rough", "day", True)]

summary = []
for i, (name, time, axis) in enumerate(run_names):
    out = scm_vs_ekman(scm_run_name=name, color=f"C{i}", day_or_night=time, equal_axis_bool=axis,
                       angle_bool=True, show_ek_height=False, print_transport=False)
    summary.append((name, out[time]))

print("\n" + "=" * 100)
print(f"{'run':8s} {'z0 [m]':>10s} {'z_low':>7s} {'eps_eq8':>10s} {'eps_scm':>10s} "
      f"{'eps_scm_vs_eq8':>15s} {'dev_U':>7s} {'dev_tau':>8s} {'d_angle':>8s}")
for name, r in summary:
    print(f"{name:8s} {r['z0']:10.3e} {r['z_low']:7.1f} {r['eps_eq8']:10.3e} {r['eps_scm']:10.3e} "
          f"{r['eps_scm_vs_eq8']:15.3f} {r['dev_U']:7.3f} {r['dev_tau']:8.3f} {r['d_angle']:8.1f}")
    
#plt.close("all")