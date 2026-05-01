"""
Timestep convergence study for the finite-time exponent measurement.

Re-run the reference + one perturbation (0.01%) at three timesteps
Δt, Δt/2, Δt/5 (with proportionally more steps so the total simulated
time is constant) and report how much λ moves with resolution. A λ
that is nearly invariant across these timesteps is the empirical
evidence that the measurement is numerically converged.
"""
import os
import csv
import numpy as np

from analysis import (
    bound_phase_mask, compute_phase_space_separation, compute_lyapunov,
    SECONDS_PER_YEAR,
)
from sim import run_simulation
from sweep import (
    POSITIONS, VELOCITIES, MASSES, DT, NUM_STEPS, EPSILON, L,
)

OUTPUT_DIR = 'output'
PCT = 0.01                             # perturbation level used for the test
                                       # (cleanest, no close encounter)
TOTAL_TIME = DT * NUM_STEPS            # keep total simulated time fixed
DT_FACTORS = [1, 2, 5]                 # Δt, Δt/2, Δt/5


def run_at(dt_factor):
    dt = DT / dt_factor
    num_steps = NUM_STEPS * dt_factor
    # Save every ``dt_factor * SAVE_EVERY`` so saved grids match.
    save_every = 10 * dt_factor
    print(f"  running Δt = {dt:.3e} s, {num_steps} steps "
          f"(save_every = {save_every})…")

    ref = run_simulation(POSITIONS.copy(), VELOCITIES.copy(), MASSES.copy(),
                         dt=dt, num_steps=num_steps, save_every=save_every,
                         epsilon=EPSILON)

    body3_speed = np.linalg.norm(VELOCITIES[2])
    dv = body3_speed * PCT / 100.0
    vel_pert = VELOCITIES.copy()
    vel_pert[2] += dv * (VELOCITIES[2] / body3_speed)
    pert = run_simulation(POSITIONS.copy(), vel_pert, MASSES.copy(),
                          dt=dt, num_steps=num_steps, save_every=save_every,
                          epsilon=EPSILON)

    div = compute_phase_space_separation(
        ref, pert, L, np.linalg.norm(VELOCITIES[2]), masses=MASSES)
    both_bound = (bound_phase_mask(ref['positions'], L, masses=MASSES)
                  & bound_phase_mask(pert['positions'], L, masses=MASSES))
    fit = compute_lyapunov(ref['times'], div, both_bound,
                           dv=dv, v_scale=np.linalg.norm(VELOCITIES[2]))

    e0 = ref['energy'][0]
    e_drift_full = float(np.max(np.abs(ref['energy'] - e0)) / abs(e0))
    fit_mask = fit['fit_mask']
    if fit_mask.sum() > 1:
        er = ref['energy'][fit_mask]
        ep = pert['energy'][fit_mask]
        ref_fit_drift = float(np.max(np.abs(er - er[0])) / abs(er[0]))
        pert_fit_drift = float(np.max(np.abs(ep - ep[0])) / abs(ep[0]))
    else:
        ref_fit_drift = float('nan')
        pert_fit_drift = float('nan')

    return dict(
        dt=float(dt),
        num_steps=int(num_steps),
        lam=float(fit['lam']) if not np.isnan(fit['lam']) else float('nan'),
        se=float(fit['se_slope']),
        r2=float(fit['r2']),
        fit_years=float(fit.get('fit_years', 0.0)),
        bound_years=float(fit['bound_years']),
        max_energy_drift_full=e_drift_full,
        reference_energy_drift_fit=ref_fit_drift,
        perturbed_energy_drift_fit=pert_fit_drift,
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    rows = []
    print(f"Timestep convergence study at perturbation = {PCT}%")
    for f in DT_FACTORS:
        print(f"Factor ×{f}:")
        r = run_at(f)
        rows.append(r)
        print(f"    λ = {r['lam']:+.4f} ± {r['se']:.4f} /yr   "
              f"R² = {r['r2']:.3f}   "
              f"fit {r['fit_years']:.1f} yr   "
              f"bound {r['bound_years']:.1f} yr   "
              f"|ΔE/E_0|_fit(ref,pert) = "
              f"{r['reference_energy_drift_fit']:.2e}, "
              f"{r['perturbed_energy_drift_fit']:.2e}")

    csv_path = os.path.join(OUTPUT_DIR, 'convergence.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dt_s', 'num_steps', 'lyapunov_per_year',
                    'se_per_year', 'r_squared',
                    'fit_window_years', 'bound_phase_years',
                    'max_energy_drift_full_reference',
                    'reference_energy_drift_fit_window',
                    'perturbed_energy_drift_fit_window'])
        for r in rows:
            w.writerow([
                f"{r['dt']:.4e}", r['num_steps'],
                f"{r['lam']:.4f}", f"{r['se']:.4f}",
                f"{r['r2']:.4f}", f"{r['fit_years']:.3f}",
                f"{r['bound_years']:.3f}",
                f"{r['max_energy_drift_full']:.3e}",
                f"{r['reference_energy_drift_fit']:.3e}",
                f"{r['perturbed_energy_drift_fit']:.3e}",
            ])
    print(f"  wrote {csv_path}")

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        dts = [r['dt'] for r in rows]
        lams = [r['lam'] for r in rows]
        ses = [r['se'] for r in rows]
        ax.errorbar(dts, lams, yerr=ses, fmt='o-', capsize=4,
                    color='#2c3e50', markersize=8)
        ax.set_xscale('log')
        ax.set_xlabel('Timestep Δt (s)')
        ax.set_ylabel('Finite-time exponent λ (1/yr)')
        ax.set_title(f'Timestep convergence of λ ({PCT}% perturbation)')
        ax.grid(True, which='both', alpha=0.3)
        ax.invert_xaxis()   # smaller Δt on the right
        fig.tight_layout()
        fig.savefig(os.path.join(OUTPUT_DIR,
                                 'plot7_timestep_convergence.png'), dpi=200)
        plt.close(fig)
        print("  plot7_timestep_convergence.png")
    except Exception as e:
        print(f"  plot skipped: {e}")


if __name__ == "__main__":
    main()
