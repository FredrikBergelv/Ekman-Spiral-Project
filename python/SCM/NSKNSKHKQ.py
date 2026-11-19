"""
Created on Mon Oct 12 18:53:30 2026

@author: fredrik
"""
from SCM.SCM_vs_eq8 import scm_vs_ekman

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