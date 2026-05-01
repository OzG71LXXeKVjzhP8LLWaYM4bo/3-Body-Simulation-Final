from gravity import (
    Body, update_velocities, rk4_step,
    total_energy, min_separation,
)
import numpy as np
import os
import csv
import signal
import sys

TIMESTEP = 2000000  # Time step in seconds (~23 days)
NUM_STEPS = 100000  # Total simulation steps


def run_simulation(positions, velocities, masses, dt, num_steps,
                   save_every=1, epsilon=1e3):
    """
    Run an N-body gravitational simulation using RK4 integration.

    Returns a dict with:
        times:          (n_saved,)
        positions:      (n_saved, n_bodies, 2)
        velocities:     (n_saved, n_bodies, 2)
        energy:         (n_saved,)          total mech. energy (softened)
        min_separation: (n_saved,)          min pairwise distance
    """
    n_saved = num_steps // save_every + 1
    n_bodies = len(masses)
    times = np.zeros(n_saved)
    pos_hist = np.zeros((n_saved, n_bodies, 2))
    vel_hist = np.zeros((n_saved, n_bodies, 2))
    energy = np.zeros(n_saved)
    minsep = np.zeros(n_saved)

    pos = positions.copy()
    vel = velocities.copy()
    pos_hist[0] = pos
    vel_hist[0] = vel
    energy[0] = total_energy(pos, vel, masses, epsilon)
    minsep[0] = min_separation(pos)
    save_idx = 1

    for step in range(1, num_steps + 1):
        pos, vel = rk4_step(pos, vel, masses, dt, epsilon)

        if step % save_every == 0:
            pos_hist[save_idx] = pos
            vel_hist[save_idx] = vel
            times[save_idx] = step * dt
            energy[save_idx] = total_energy(pos, vel, masses, epsilon)
            minsep[save_idx] = min_separation(pos)
            save_idx += 1

    return {
        'times':          times[:save_idx],
        'positions':      pos_hist[:save_idx],
        'velocities':     vel_hist[:save_idx],
        'energy':         energy[:save_idx],
        'min_separation': minsep[:save_idx],
    }

def create_celestial_bodies():
    mass1 = 1e25
    mass2 = 1e25
    orbit = 1e10
    velocity2 = np.sqrt(6.674e-11 * mass2 / orbit)

    body1 = Body(x=0, y=0, mass=mass1, vx=0, vy=0, color=(255, 0, 0))
    body2 = Body(x=orbit, y=0, mass=mass2, vx=0, vy=-velocity2, color=(0, 0, 255))

    return [body1, body2]

def main():
    bodies = create_celestial_bodies()
    time_in_simulator = 0

    os.makedirs('output', exist_ok=True)

    with open('output/output.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'time',
            'distance',
            'body1_vx', 'body1_vy',
            'body2_vx', 'body2_vy',
        ])

    def handle_sigint(sig, frame):
        print(f"\nStopped at t = {time_in_simulator / (24 * 3600 * 365):.2f} years")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_sigint)

    print(f"Running simulation for {NUM_STEPS} steps...")

    for step in range(NUM_STEPS):
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                update_velocities(bodies[i], bodies[j], TIMESTEP)

        for body in bodies:
            body.update_position(TIMESTEP)

        time_in_simulator += TIMESTEP

        if time_in_simulator % (24 * 3600 * 365) < TIMESTEP:
            years = round(time_in_simulator / (24 * 3600 * 365), 2)
            with open('output/output.csv', 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    years,
                    round(np.hypot(bodies[0].x - bodies[1].x, bodies[0].y - bodies[1].y) / 1000, 2),
                    round(bodies[0].vx / 1000, 2), round(bodies[0].vy / 1000, 2),
                    round(bodies[1].vx / 1000, 2), round(bodies[1].vy / 1000, 2),
                ])

        if (step + 1) % 10000 == 0:
            years = time_in_simulator / (24 * 3600 * 365)
            print(f"  Step {step + 1}/{NUM_STEPS} ({years:.1f} years)")

    total_years = time_in_simulator / (24 * 3600 * 365)
    print(f"Done. Simulated {total_years:.1f} years. Output saved to output/output.csv")

if __name__ == "__main__":
    main()
