"""
Analysis for the equal-mass equilateral Lagrange three-body perturbation
experiment.

Outputs
-------
plot1_trajectories.png           reference vs most-perturbed x-y traces
plot2_divergence.png             COM-frame phase-space separation for every δv
plot3_lyapunov_fit.png           ln(D) vs time with bound-phase linear fits
plot4_lyapunov_vs_perturbation.png
plot5_energy_conservation.png    |ΔE/E_0| vs time, reference + worst case
plot6_min_separation.png         pairwise min-separation vs time
lyapunov_summary.csv             processed results table

Bound-phase detection
---------------------
The equal-mass Lagrange configuration is a linearly unstable relative
equilibrium. Eventually, numerical and physical perturbations drive bodies
out of the mutual interaction region and divergence transitions from
exponential instability growth to linear ballistic drift of escaped bodies.
We detect the bounded phase as the initial contiguous interval
during which *every* body's distance from the instantaneous centre of
mass remains below ``BOUND_RADIUS_FACTOR * L``.  The finite-time exponent is
then fit only on the interior of this interval, discarding an initial
5% settle-in region and a final 10% buffer before escape.
"""
import numpy as np
import matplotlib.pyplot as plt
import csv
import os
import json

SECONDS_PER_YEAR = 3600 * 24 * 365.25
OUTPUT_DIR = 'output'

# Bound-phase threshold: any body more than 5·L from the centre of mass
# counts as "departing" the interaction region.
BOUND_RADIUS_FACTOR = 5.0

# Fit the exponential-growth regime only. D is a dimensionless COM-frame
# full-state norm over all bodies, with COM-subtracted positions scaled by L
# and COM-subtracted velocities scaled by v_circ.
FIT_START_FACTOR = 3.0       # start once D > factor · |δv| / v_circ
FIT_STOP_PHASE_NORM = 0.30   # stop before orbital-scale saturation
SENSITIVITY_START_FACTORS = [2.0, 3.0, 5.0]
SENSITIVITY_STOP_NORMS = [0.20, 0.30, 0.50]
ENERGY_DRIFT_REJECT_THRESHOLD = 1.0e-3
REPRESENTATIVE_MAX_PCT = 0.1


def load_data():
    ref = np.load(os.path.join(OUTPUT_DIR, 'reference.npz'))
    with open(os.path.join(OUTPUT_DIR, 'experiment_metadata.json')) as f:
        metadata = json.load(f)
    perturbation_pcts = metadata['perturbation_pcts']
    perturbed = {pct: np.load(os.path.join(OUTPUT_DIR,
                                           f'perturbed_{pct:.4f}pct.npz'))
                 for pct in perturbation_pcts}
    return ref, perturbed, metadata


def _as_mass_weights(masses, n_bodies):
    if masses is None:
        return np.ones(n_bodies, dtype=float)
    weights = np.asarray(masses, dtype=float)
    if weights.shape != (n_bodies,):
        raise ValueError(f"masses must have shape ({n_bodies},)")
    return weights


def _subtract_com(values, masses):
    """Subtract the mass-weighted centre-of-mass vector from each frame."""
    weights = _as_mass_weights(masses, values.shape[1])
    com = np.sum(values * weights[None, :, None], axis=1, keepdims=True) \
          / np.sum(weights)
    return values - com


def compute_phase_space_separation(ref, pert, L, v_scale, masses=None):
    """Dimensionless COM-frame full phase-space separation over all bodies."""
    ref_pos = _subtract_com(ref['positions'], masses)
    pert_pos = _subtract_com(pert['positions'], masses)
    ref_vel = _subtract_com(ref['velocities'], masses)
    pert_vel = _subtract_com(pert['velocities'], masses)
    dr = (pert_pos - ref_pos) / L
    dv = (pert_vel - ref_vel) / v_scale
    return np.sqrt(np.sum(dr * dr, axis=(1, 2)) + np.sum(dv * dv, axis=(1, 2)))


def bound_phase_mask(positions, L, masses=None):
    """Return a boolean mask selecting the initial contiguous interval
    during which every body remains within BOUND_RADIUS_FACTOR·L of the
    centre of mass.  ``positions`` has shape (T, N, 2).
    """
    weights = _as_mass_weights(masses, positions.shape[1])
    com = np.sum(positions * weights[None, :, None], axis=1, keepdims=True) \
          / np.sum(weights)
    r_from_com = np.sqrt(np.sum((positions - com)**2, axis=2))  # (T, N)
    within = np.all(r_from_com < BOUND_RADIUS_FACTOR * L, axis=1)  # (T,)
    if not within[0]:
        return within  # shouldn't happen; return whatever we have
    # first index where a body escapes
    escape_idx = np.argmax(~within) if (~within).any() else len(within)
    mask = np.zeros_like(within)
    mask[:escape_idx] = True
    return mask


def compute_lyapunov(times_s, divergence, bound_mask,
                     dv=None, v_scale=None,
                     start_factor=FIT_START_FACTOR,
                     stop_norm=FIT_STOP_PHASE_NORM):
    """Linear fit of ln(COM-frame full-state separation) on the growth window.

    The window is the intersection of:
      * the bounded phase (bound_mask),
      * divergence strictly above a settle-in floor
        (start_factor · dv/v_scale), if dv, v_scale provided,
      * divergence strictly below a dimensionless saturation ceiling.
    """
    combined = bound_mask & (divergence > 0)
    if combined.sum() < 10:
        return dict(lam=np.nan, slope=np.nan, intercept=np.nan,
                    r2=np.nan, fit_mask=np.zeros_like(times_s, dtype=bool),
                    se_slope=np.nan, n=0, bound_years=0.0)

    idx = np.where(combined)[0]
    n_bound = len(idx)
    lo_div = (start_factor * dv / v_scale) if (
        dv is not None and v_scale
    ) else 0.0
    hi_div = stop_norm
    window = (divergence > lo_div) & (divergence < hi_div) & combined
    fit_idx = np.where(window)[0]
    if len(fit_idx) < 10:
        return dict(lam=np.nan, slope=np.nan, intercept=np.nan,
                    r2=np.nan, fit_mask=np.zeros_like(times_s, dtype=bool),
                    se_slope=np.nan, n=0, bound_years=0.0)
    # keep the window contiguous: once we've left it for good, stop
    # (avoids rejoining after a brief dip).
    first = fit_idx[0]
    # include only the first contiguous run of True's from `first`
    mask_win = np.zeros_like(times_s, dtype=bool)
    mask_win[first:] = window[first:]
    # first index after `first` where window turns False
    trailing = np.where(~window[first:])[0]
    if len(trailing) > 0:
        mask_win[first + trailing[0]:] = False
    fit_idx = np.where(mask_win)[0]
    if len(fit_idx) < 10:
        return dict(lam=np.nan, slope=np.nan, intercept=np.nan,
                    r2=np.nan, fit_mask=np.zeros_like(times_s, dtype=bool),
                    se_slope=np.nan, n=0, bound_years=0.0)

    t = times_s[fit_idx]
    y = np.log(divergence[fit_idx])
    slope, intercept = np.polyfit(t, y, 1)
    y_hat = slope * t + intercept
    ss_res = np.sum((y - y_hat)**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # standard error of slope:  sqrt( (ss_res / (n-2)) / Σ (t-t̄)² )
    n = len(t)
    se_slope = np.sqrt((ss_res / max(n - 2, 1))
                       / np.sum((t - np.mean(t))**2))

    fit_mask = np.zeros_like(times_s, dtype=bool)
    fit_mask[fit_idx] = True

    bound_years = (times_s[idx[-1]] - times_s[idx[0]]) / SECONDS_PER_YEAR
    fit_years = (times_s[fit_idx[-1]] - times_s[fit_idx[0]]) \
                / SECONDS_PER_YEAR

    return dict(
        lam=slope * SECONDS_PER_YEAR,
        slope=slope,
        intercept=intercept,
        r2=r2,
        fit_mask=fit_mask,
        se_slope=se_slope * SECONDS_PER_YEAR,
        n=n,
        bound_years=bound_years,
        fit_years=fit_years,
    )


# ── Plots ────────────────────────────────────────────────────────────────

def plot_trajectories(ref, perturbed, pcts, L, masses=None):
    max_pct = max(pcts)
    pert = perturbed[max_pct]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['#e74c3c', '#3498db', '#2ecc71']
    labels = ['Body 1', 'Body 2', 'Body 3']

    # Restrict both panels to the contiguous bound phase only, so we
    # compare the bounded interaction (not the post-escape ballistic drift)
    # in both cases.
    panels = [
        (ax1, ref['positions'],  'Reference (unperturbed, Lagrange circular)'),
        (ax2, pert['positions'], f'Perturbed ({max_pct}% of |v_3|)'),
    ]
    # shared axis window sized to L
    lim = 1.5 * L / 1e9
    for ax, pos, title in panels:
        rel_pos = _subtract_com(pos, masses)
        mask = bound_phase_mask(pos, L, masses=masses)
        last = np.argmax(~mask) if (~mask).any() else len(mask)
        for i in range(3):
            ax.plot(rel_pos[:last, i, 0] / 1e9, rel_pos[:last, i, 1] / 1e9,
                    color=colors[i], alpha=0.7, linewidth=0.5, label=labels[i])
            ax.plot(rel_pos[0, i, 0] / 1e9, rel_pos[0, i, 1] / 1e9,
                    'o', color=colors[i], markersize=7, markeredgecolor='k')
        ax.set_xlabel('x (Gm)')
        ax.set_ylabel('y (Gm)')
        ax.set_title(title)
        ax.set_aspect('equal')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        'COM-frame trajectories during the bounded phase '
        '(reference vs maximally perturbed)', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot1_trajectories.png'), dpi=200)
    plt.close(fig)
    print("  plot1_trajectories.png")


def plot_divergence(ref, perturbed, pcts, L, v_scale, masses=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    years = ref['times'] / SECONDS_PER_YEAR
    for pct in pcts:
        div = compute_phase_space_separation(
            ref, perturbed[pct], L, v_scale, masses=masses)
        ax.semilogy(years, np.maximum(div, 1e-12),
                    label=f'{pct}%', linewidth=1)
    ax.set_xlabel('Time (years)')
    ax.set_ylabel('Dimensionless COM-frame phase-space separation D(t)')
    ax.set_title('COM-frame full-state separation vs time (log scale)')
    ax.legend(title='Perturbation δv')
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot2_divergence.png'), dpi=200)
    plt.close(fig)
    print("  plot2_divergence.png")


def _energy_drift(energy, mask):
    e = energy[mask]
    return (float(np.max(np.abs(e - e[0])) / abs(e[0]))
            if len(e) > 1 else float('nan'))


def _min_sep_in_mask(min_separation, mask):
    values = min_separation[mask]
    return float(np.min(values)) if len(values) else float('nan')


def _exclusion_reason(pct, e_bound_drift):
    if np.isfinite(e_bound_drift) and e_bound_drift > ENERGY_DRIFT_REJECT_THRESHOLD:
        return 'energy_drift_failure'
    if pct > REPRESENTATIVE_MAX_PCT:
        return 'large_probe_short_window'
    return ''


def plot_lyapunov_fit(ref, perturbed, pcts, L, v_scale, masses=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    times_s = ref['times']
    years = times_s / SECONDS_PER_YEAR

    ref_bound = bound_phase_mask(ref['positions'], L, masses=masses)

    summary = {}
    for pct in pcts:
        pert = perturbed[pct]
        div = compute_phase_space_separation(
            ref, pert, L, v_scale, masses=masses)
        pert_bound = bound_phase_mask(pert['positions'], L, masses=masses)
        both_bound = ref_bound & pert_bound
        dv = float(pert['delta_v']) if 'delta_v' in pert else None

        fit = compute_lyapunov(times_s, div, both_bound,
                               dv=dv, v_scale=v_scale)
        e_bound_drift = _energy_drift(pert['energy'], both_bound)
        e_fit_drift = _energy_drift(pert['energy'], fit['fit_mask'])
        min_sep_fit = _min_sep_in_mask(pert['min_separation'], fit['fit_mask'])
        exclusion_reason = _exclusion_reason(pct, e_bound_drift)

        summary[pct] = dict(
            lam=fit['lam'], se=fit['se_slope'], r2=fit['r2'],
            delta_v=float(pert['delta_v']) if 'delta_v' in pert else 0.0,
            max_divergence=float(np.max(div)),
            bound_years=fit['bound_years'],
            fit_years=fit.get('fit_years', 0.0),
            min_sep=float(np.min(pert['min_separation'])),
            min_sep_fit=min_sep_fit,
            max_energy_drift=float(np.max(np.abs(
                pert['energy'] - pert['energy'][0])) / abs(pert['energy'][0])),
            bound_energy_drift=e_bound_drift,
            fit_energy_drift=e_fit_drift,
            excluded_from_representative_mean=bool(exclusion_reason),
            exclusion_reason=exclusion_reason,
        )

        shown = div > 0
        ax.plot(years[shown], np.log(div[shown]),
                alpha=0.5, linewidth=0.8, label=f'{pct}%')

        if not np.isnan(fit['slope']):
            t_fit = times_s[fit['fit_mask']]
            y_fit = fit['slope'] * t_fit + fit['intercept']
            ax.plot(t_fit / SECONDS_PER_YEAR, y_fit, '--', linewidth=1.5,
                    label=f'  fit: λ={fit["lam"]:.3f}/yr '
                          f'R²={fit["r2"]:.2f}')

    # annotate saturation ceiling as horizontal reference line
    ax.axhline(np.log(FIT_STOP_PHASE_NORM), color='grey',
               linestyle=':', linewidth=1, alpha=0.6,
               label=f'saturation ln(D={FIT_STOP_PHASE_NORM:g})')
    ax.set_xlabel('Time (years)')
    ax.set_ylabel('ln(D)')
    ax.set_title(
        r'Finite-time instability fits on the COM-frame growth window')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot3_lyapunov_fit.png'), dpi=200)
    plt.close(fig)
    print("  plot3_lyapunov_fit.png")
    return summary


def plot_lyapunov_vs_perturbation(summary, pcts):
    fig, ax = plt.subplots(figsize=(8, 6))
    xs, ys, ses = [], [], []
    for pct in pcts:
        s = summary[pct]
        if not np.isnan(s['lam']):
            xs.append(pct)
            ys.append(s['lam'])
            ses.append(s['se'])
    ax.errorbar(xs, ys, yerr=ses, fmt='o-', capsize=4,
                markersize=8, linewidth=1.5, color='#2c3e50',
                label='all five perturbation levels')
    ax.set_xscale('log')
    if ys:
        ax.axhline(np.mean(ys), linestyle='--', color='#e74c3c', alpha=0.7,
                   label=f'arithmetic mean = {np.mean(ys):.3f}/yr')
        clean = [(x, y) for x, y in zip(xs, ys)
                 if not summary[x]['excluded_from_representative_mean']]
        if len(clean) >= 2:
            ys_clean = [y for _, y in clean]
            ax.axhline(np.mean(ys_clean), linestyle=':', color='#27ae60',
                       alpha=0.8,
                       label=f'representative small-p mean = {np.mean(ys_clean):.3f}/yr')
        ax.legend(loc='lower left', fontsize=9)
    ax.set_ylim(0, 1.3)
    ax.set_xlabel('Perturbation magnitude (% of |v_3|)')
    ax.set_ylabel('Finite-time exponent λ (1/year)')
    ax.set_title('Finite-time exponent vs perturbation magnitude')
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR,
                             'plot4_lyapunov_vs_perturbation.png'), dpi=200)
    plt.close(fig)
    print("  plot4_lyapunov_vs_perturbation.png")


def plot_energy(ref, perturbed, pcts):
    fig, ax = plt.subplots(figsize=(10, 5))
    years = ref['times'] / SECONDS_PER_YEAR
    e0 = ref['energy'][0]
    ax.semilogy(years, np.abs(ref['energy'] - e0) / abs(e0),
                label='reference', color='k', linewidth=1)
    for pct in pcts:
        pert = perturbed[pct]
        ep0 = pert['energy'][0]
        ax.semilogy(years, np.abs(pert['energy'] - ep0) / abs(ep0),
                    label=f'{pct}%', alpha=0.6, linewidth=0.8)
    ax.set_xlabel('Time (years)')
    ax.set_ylabel('|ΔE / E_0|  (log scale)')
    ax.set_title('Relative energy drift (RK4 numerical conservation)')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR,
                             'plot5_energy_conservation.png'), dpi=200)
    plt.close(fig)
    print("  plot5_energy_conservation.png")


def plot_min_separation(ref, perturbed, pcts, epsilon):
    fig, ax = plt.subplots(figsize=(10, 5))
    years = ref['times'] / SECONDS_PER_YEAR
    ax.semilogy(years, ref['min_separation'],
                label='reference', color='k', linewidth=1)
    for pct in pcts:
        ax.semilogy(years, perturbed[pct]['min_separation'],
                    label=f'{pct}%', alpha=0.6, linewidth=0.8)
    ax.axhline(epsilon, color='red', linestyle=':', linewidth=1.2,
               label=f'softening ε = {epsilon:.0e} m')
    ax.set_xlabel('Time (years)')
    ax.set_ylabel('Minimum pairwise separation (m, log scale)')
    ax.set_title('Closest approach between bodies vs time')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR,
                             'plot6_min_separation.png'), dpi=200)
    plt.close(fig)
    print("  plot6_min_separation.png")


def save_summary_csv(summary, pcts):
    path = os.path.join(OUTPUT_DIR, 'lyapunov_summary.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'perturbation_pct', 'delta_v_ms',
            'lyapunov_per_year', 'se_lambda_per_year', 'r_squared',
            'fit_window_years', 'bound_phase_years',
            'max_phase_space_separation',
            'min_separation_m',
            'max_energy_drift_full_run',
            'max_energy_drift_bound_phase',
            'max_energy_drift_fit_window',
            'min_separation_fit_window_m',
            'excluded_from_representative_mean',
            'exclusion_reason',
        ])
        for pct in pcts:
            s = summary[pct]
            w.writerow([
                pct,
                f"{s['delta_v']:.6e}",
                f"{s['lam']:.4f}"    if not np.isnan(s['lam']) else 'N/A',
                f"{s['se']:.4f}"     if not np.isnan(s['se'])  else 'N/A',
                f"{s['r2']:.4f}"     if not np.isnan(s['r2'])  else 'N/A',
                f"{s['fit_years']:.3f}",
                f"{s['bound_years']:.3f}",
                f"{s['max_divergence']:.4e}",
                f"{s['min_sep']:.4e}",
                f"{s['max_energy_drift']:.3e}",
                f"{s['bound_energy_drift']:.3e}",
                f"{s['fit_energy_drift']:.3e}",
                f"{s['min_sep_fit']:.4e}",
                int(s['excluded_from_representative_mean']),
                s['exclusion_reason'],
            ])
    print(f"  lyapunov_summary.csv")


def save_sensitivity_csv(ref, perturbed, pcts, L, v_scale, masses=None):
    path = os.path.join(OUTPUT_DIR, 'fit_window_sensitivity.csv')
    times_s = ref['times']
    ref_bound = bound_phase_mask(ref['positions'], L, masses=masses)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([
            'perturbation_pct', 'start_factor', 'stop_phase_norm',
            'lambda_per_year', 'r_squared', 'fit_window_years',
        ])
        for pct in pcts:
            pert = perturbed[pct]
            div = compute_phase_space_separation(
                ref, pert, L, v_scale, masses=masses)
            both_bound = ref_bound & bound_phase_mask(
                pert['positions'], L, masses=masses)
            dv = float(pert['delta_v']) if 'delta_v' in pert else None
            for start_factor in SENSITIVITY_START_FACTORS:
                for stop_norm in SENSITIVITY_STOP_NORMS:
                    fit = compute_lyapunov(
                        times_s, div, both_bound, dv=dv, v_scale=v_scale,
                        start_factor=start_factor, stop_norm=stop_norm,
                    )
                    w.writerow([
                        pct, f"{start_factor:.1f}", f"{stop_norm:.2f}",
                        f"{fit['lam']:.4f}" if not np.isnan(fit['lam']) else 'N/A',
                        f"{fit['r2']:.4f}" if not np.isnan(fit['r2']) else 'N/A',
                        f"{fit.get('fit_years', 0.0):.3f}",
                    ])
    print("  fit_window_sensitivity.csv")


def main():
    print("Loading simulation data…")
    ref, perturbed, metadata = load_data()
    pcts = metadata['perturbation_pcts']
    cvs = metadata['controlled_variables']
    L = np.linalg.norm(np.array(cvs['initial_positions_m'][0])
                       - np.array(cvs['initial_positions_m'][1]))
    v_scale = float(cvs['v_circ_ms'])
    epsilon = cvs['softening_m']
    masses = np.array(cvs['masses_kg'], dtype=float)

    print("Generating plots…")
    plot_trajectories(ref, perturbed, pcts, L, masses=masses)
    plot_divergence(ref, perturbed, pcts, L, v_scale, masses=masses)
    summary = plot_lyapunov_fit(ref, perturbed, pcts, L, v_scale, masses=masses)
    plot_lyapunov_vs_perturbation(summary, pcts)
    plot_energy(ref, perturbed, pcts)
    plot_min_separation(ref, perturbed, pcts, epsilon)
    save_summary_csv(summary, pcts)
    save_sensitivity_csv(ref, perturbed, pcts, L, v_scale, masses=masses)

    print("\nFinite-time exponent summary (COM-frame bound-phase fit):")
    for pct in pcts:
        s = summary[pct]
        if np.isnan(s['lam']):
            print(f"  {pct:>6.3f}%:  fit failed")
        else:
            reason = s['exclusion_reason'] or 'representative'
            print(f"  {pct:>6.3f}%:  λ = {s['lam']:+.4f} ± "
                  f"{s['se']:.4f} /yr   R² = {s['r2']:.3f}   "
                  f"fit {s['fit_years']:.1f} yr / bound "
                  f"{s['bound_years']:.1f} yr   "
                  f"|ΔE/E|_fit ≤ {s['fit_energy_drift']:.1e}   "
                  f"{reason}")
    vals = [summary[p]['lam'] for p in pcts
            if not np.isnan(summary[p]['lam'])]
    clean = [summary[p]['lam'] for p in pcts
             if (not np.isnan(summary[p]['lam'])
                 and not summary[p]['excluded_from_representative_mean'])]
    if len(vals) > 1:
        m = np.mean(vals); s = np.std(vals, ddof=1); se = s / np.sqrt(len(vals))
        print(f"\n  arithmetic mean across IV levels = {m:.4f} /yr "
              f"(variation s.d. = {s:.4f}, N = {len(vals)})")
    if len(clean) > 1:
        m = np.mean(clean); s = np.std(clean, ddof=1); se = s / np.sqrt(len(clean))
        print(f"  representative small-perturbation mean = {m:.4f} /yr "
              f"(variation s.d. = {s:.4f}, N = {len(clean)})")
        print(f"  e-folding time τ = 1/λ̄ = {1/m:.2f} yr")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
