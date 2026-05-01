import numpy as np

G = 6.67430e-11

class Body:
    def __init__(self, x, y, mass, vx=0, vy=0, color=(255, 255, 255)):
        self.x = x
        self.y = y
        self.mass = mass
        self.vx = vx
        self.vy = vy
        self.color = color

    def update_position(self, dt):
        """Update the position of the body based on its velocity."""
        self.x += self.vx * dt
        self.y += self.vy * dt

    def calculate_gravitational_force(self, other):
        """Calculate the gravitational force between this body and another body."""
        dx = other.x - self.x
        dy = other.y - self.y
        epsilon = 1e3
        distance = np.sqrt(dx ** 2 + dy ** 2 + epsilon ** 2)

        force = G * self.mass * other.mass / distance ** 2

        fx = force * dx / distance
        fy = force * dy / distance

        return fx, fy

def update_velocities(body1, body2, dt):
    """Update the velocities of two bodies based on the gravitational force they exert on each other."""
    fx, fy = body1.calculate_gravitational_force(body2)

    body1.vx += fx / body1.mass * dt
    body1.vy += fy / body1.mass * dt

    body2.vx -= fx / body2.mass * dt
    body2.vy -= fy / body2.mass * dt


def compute_accelerations(positions, masses, epsilon=1e3):
    """
    Compute gravitational accelerations for all bodies using numpy arrays.

    Args:
        positions: array of shape (n_bodies, 2) with x, y for each body
        masses: array of shape (n_bodies,) with mass of each body
        epsilon: softening length in meters to prevent singularities

    Returns:
        accelerations: array of shape (n_bodies, 2)
    """
    n = len(masses)
    acc = np.zeros_like(positions)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            diff = positions[j] - positions[i]
            dist = np.sqrt(np.sum(diff**2) + epsilon**2)
            acc[i] += G * masses[j] / dist**3 * diff
    return acc


def total_energy(positions, velocities, masses, epsilon=1e3):
    """Kinetic + softened gravitational potential energy.

    Uses the same softening as ``compute_accelerations`` so that the
    reported energy is the conserved quantity of the softened potential:
        U_ij = -G m_i m_j / sqrt(|r_ij|^2 + epsilon^2).
    """
    kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    n = len(masses)
    potential = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            diff = positions[j] - positions[i]
            dist = np.sqrt(np.sum(diff**2) + epsilon**2)
            potential -= G * masses[i] * masses[j] / dist
    return kinetic + potential


def min_separation(positions):
    """Minimum pairwise distance between bodies (no softening)."""
    n = len(positions)
    d = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            diff = positions[j] - positions[i]
            d = min(d, float(np.sqrt(np.sum(diff**2))))
    return d


def rk4_step(positions, velocities, masses, dt, epsilon=1e3):
    """
    Perform one step of 4th-order Runge-Kutta integration.

    Args:
        positions: array of shape (n_bodies, 2)
        velocities: array of shape (n_bodies, 2)
        masses: array of shape (n_bodies,)
        dt: timestep in seconds
        epsilon: softening length

    Returns:
        new_positions: array of shape (n_bodies, 2)
        new_velocities: array of shape (n_bodies, 2)
    """
    # k1
    a1 = compute_accelerations(positions, masses, epsilon)
    k1_v = a1 * dt
    k1_x = velocities * dt

    # k2
    a2 = compute_accelerations(positions + 0.5 * k1_x, masses, epsilon)
    k2_v = a2 * dt
    k2_x = (velocities + 0.5 * k1_v) * dt

    # k3
    a3 = compute_accelerations(positions + 0.5 * k2_x, masses, epsilon)
    k3_v = a3 * dt
    k3_x = (velocities + 0.5 * k2_v) * dt

    # k4
    a4 = compute_accelerations(positions + k3_x, masses, epsilon)
    k4_v = a4 * dt
    k4_x = (velocities + k3_v) * dt

    new_positions = positions + (k1_x + 2*k2_x + 2*k3_x + k4_x) / 6
    new_velocities = velocities + (k1_v + 2*k2_v + 2*k3_v + k4_v) / 6

    return new_positions, new_velocities
