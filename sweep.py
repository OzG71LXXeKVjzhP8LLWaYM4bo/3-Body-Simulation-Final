"""
Perturbation sweep experiment for an equal-mass equilateral three-body
Lagrange configuration.

Research Question
-----------------
Within the equal-mass, equal-mutual-distance, coplanar (2D) three-body
system initialised at the circular Lagrange equilibrium, how does a small
tangential velocity perturbation applied to one body affect the long-term
full phase-space divergence, and what finite-time exponent λ characterises
that divergence?

Variables
---------
IV:  Velocity perturbation magnitude |δv| on body 3.
DV:  (i) D(t), the dimensionless full phase-space separation from the
     reference run; (ii) λ, the finite-time exponent extracted from ln(D)
     during the bounded phase.
CVs: Masses (equal), initial positions (equilateral triangle, COM at
     origin), initial velocities (100% of circular Lagrange speed,
     tangential, counter-clockwise), timestep Δt, number of steps N,
     integration method (RK4), softening length ε.

Why V_FRAC = 1.0
-----------------
The equal-mass equilateral Lagrange triangle is the unique symmetric
three-body relative equilibrium. In the Gascheau/Routh criterion,
(Σ_{i<j} m_i m_j) / (Σ_i m_i)^2 < 1/27 is required for linear stability.
For equal masses this ratio is 1/3, so the condition fails and the
configuration is linearly unstable. Starting at the equilibrium and
perturbing body 3 alone therefore gives a controlled way to measure
finite-time exponential instability before escape: the reference run sits
near the equilibrium for many orbital periods, while each perturbed run
departs from it during the bounded phase.
"""
import numpy as np
import os
import json
from sim import run_simulation
from gravity import G

# === Simulation parameters ===
DT = 10_000           # timestep in seconds (~2.78 hours).
                      # Orbital period T_orb = 2π (L/√3) / v_circ
                      # ≈ 1.40e8 s, so one period is resolved by
                      # ~14,000 steps.
NUM_STEPS = 280_000   # ~89 years of simulated time.
SAVE_EVERY = 10       # 28,001 saved frames per run.

# === Initial conditions: equilateral triangle, COM at origin ===
M = 1.0e25            # mass of each body (kg)
L = 1.0e10            # side length of the equilateral triangle (m)

# Place the three bodies at the vertices of an equilateral triangle
# centred on the origin; COM at the origin by symmetry.
POSITIONS = np.array([
    [-L / 2.0, -L / (2.0 * np.sqrt(3.0))],   # Body 1 (bottom-left)
    [ L / 2.0, -L / (2.0 * np.sqrt(3.0))],   # Body 2 (bottom-right)
    [ 0.0,      L /  np.sqrt(3.0)      ],    # Body 3 (top, perturbed)
])

MASSES = np.array([M, M, M])

# Circular Lagrange speed for the equal-mass equilateral configuration:
#     v_circ = sqrt(G M / L)
# Derivation: each body sits at circumradius R = L/√3; the net radial
# gravitational force from the other two bodies (each at distance L,
# each contribution at 30° to the radial direction) is
#     F_rad = 2 G M^2 / L^2 · cos(30°) = √3 G M^2 / L^2.
# Setting F_rad = M v^2 / R and using R = L/√3 gives
#     √3 G M^2 / L^2 = √3 M v^2 / L   =>   v^2 = G M / L.
V_CIRC = np.sqrt(G * M / L)
V_FRAC = 1.0                  # exact Lagrange circular speed
V_MAG  = V_FRAC * V_CIRC

EPSILON = 1.0e3               # softening length (m)

# Perturbation levels (percentage of body 3's initial speed)
PERTURBATION_PCTS = [0.001, 0.01, 0.1, 1.0, 5.0]


def tangential_velocity(pos, speed):
    """Counterclockwise tangential velocity at position ``pos`` relative
    to the origin."""
    r = np.sqrt(pos[0]**2 + pos[1]**2)
    return np.array([-speed * pos[1] / r, speed * pos[0] / r])


VELOCITIES = np.array([
    tangential_velocity(POSITIONS[0], V_MAG),
    tangential_velocity(POSITIONS[1], V_MAG),
    tangential_velocity(POSITIONS[2], V_MAG),
])


def _save_run(path, result, pct, dv=None):
    payload = {
        'times':          result['times'],
        'positions':      result['positions'],
        'velocities':     result['velocities'],
        'energy':         result['energy'],
        'min_separation': result['min_separation'],
        'masses':         MASSES,
        'dt':             DT,
        'perturbation_pct': pct,
    }
    if dv is not None:
        payload['delta_v'] = dv
    np.savez_compressed(path, **payload)


def run_experiment():
    os.makedirs('output', exist_ok=True)

    body3_speed = np.linalg.norm(VELOCITIES[2])
    orbital_radius = L / np.sqrt(3.0)
    orbital_period = 2.0 * np.pi * orbital_radius / V_CIRC
    total_time = NUM_STEPS * DT

    print(f"v_circ = {V_CIRC:.3f} m/s, |v_3| = {body3_speed:.3f} m/s")
    print(f"Orbital period T_orb = {orbital_period:.3e} s "
          f"({orbital_period / (3600*24*365.25):.2f} yr)")
    print(f"Simulated time = {total_time:.3e} s "
          f"({total_time / (3600*24*365.25):.2f} yr, "
          f"{total_time / orbital_period:.1f} T_orb)")

    # --- Reference run ------------------------------------------------
    print(f"\nReference simulation: {NUM_STEPS} steps @ dt = {DT} s")
    ref = run_simulation(
        POSITIONS.copy(), VELOCITIES.copy(), MASSES.copy(),
        dt=DT, num_steps=NUM_STEPS, save_every=SAVE_EVERY, epsilon=EPSILON,
    )
    _save_run('output/reference.npz', ref, pct=0.0)
    e0 = ref['energy'][0]
    e_drift = np.max(np.abs(ref['energy'] - e0)) / abs(e0)
    print(f"  E_0 = {e0:.6e} J   max |ΔE/E_0| = {e_drift:.3e}")
    print(f"  min pairwise separation over run = "
          f"{np.min(ref['min_separation']):.3e} m")

    # --- Perturbed runs -----------------------------------------------
    results = {}
    for pct in PERTURBATION_PCTS:
        dv = body3_speed * pct / 100.0
        print(f"\nPerturbation {pct}%  (dv = {dv:.6e} m/s)")

        vel_pert = VELOCITIES.copy()
        v3_dir = VELOCITIES[2] / body3_speed
        vel_pert[2] += dv * v3_dir

        run = run_simulation(
            POSITIONS.copy(), vel_pert, MASSES.copy(),
            dt=DT, num_steps=NUM_STEPS, save_every=SAVE_EVERY, epsilon=EPSILON,
        )
        _save_run(f'output/perturbed_{pct:.4f}pct.npz', run, pct=pct, dv=dv)

        dr = (run['positions'] - ref['positions']) / L
        dv_state = (run['velocities'] - ref['velocities']) / V_CIRC
        div = np.sqrt(np.sum(dr * dr, axis=(1, 2))
                      + np.sum(dv_state * dv_state, axis=(1, 2)))
        e_drift_p = np.max(np.abs(run['energy'] - run['energy'][0])) \
                    / abs(run['energy'][0])
        results[str(pct)] = {
            'delta_v':         float(dv),
            'max_divergence':  float(np.max(div)),
            'final_divergence': float(div[-1]),
            'max_energy_drift': float(e_drift_p),
            'min_separation':   float(np.min(run['min_separation'])),
        }
        print(f"  max |Δr| = {np.max(div):.3e} m,  "
              f"max |ΔE/E_0| = {e_drift_p:.3e}")

    # --- Metadata -----------------------------------------------------
    metadata = {
        'research_question': (
            'Within the equal-mass equilateral three-body Lagrange '
            'configuration, how does a small velocity perturbation on '
            'one body affect the full phase-space divergence, and what '
            'finite-time exponent characterises it?'
        ),
        'subtype': ('equal-mass, equal-mutual-distance, coplanar (2D); '
                    'initial condition = circular Lagrange equilibrium '
                    '(linearly unstable for equal masses)'),
        'independent_variable': 'Perturbation |dv| on body 3 velocity',
        'dependent_variable':   'Dimensionless full-state separation D(t) '
                                'and fitted finite-time exponent lambda',
        'controlled_variables': {
            'masses_kg':              MASSES.tolist(),
            'initial_positions_m':    POSITIONS.tolist(),
            'initial_velocities_ms':  VELOCITIES.tolist(),
            'v_circ_ms':              float(V_CIRC),
            'orbital_radius_m':       float(orbital_radius),
            'velocity_fraction':      float(V_FRAC),
            'timestep_s':             DT,
            'num_steps':              NUM_STEPS,
            'save_every':             SAVE_EVERY,
            'integration_method':     'RK4 (4th-order Runge-Kutta)',
            'softening_m':            EPSILON,
            'orbital_period_s':       float(orbital_period),
        },
        'perturbation_pcts':     PERTURBATION_PCTS,
        'body3_initial_speed_ms': float(body3_speed),
        'results_summary':       results,
    }
    with open('output/experiment_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\nExperiment complete. Data saved to output/")


if __name__ == "__main__":
    run_experiment()
