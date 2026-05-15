# Landau-Ginzburg Noogenesis Model with Retrocausal Perturbations
# Metta Thomas, 2026

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def noogenesis_ode(t, phi, r=1.0, u=1.0, a=0.0, omega=0.5, theta=np.pi/2):
    zeta = a * np.sin(omega * t + theta)
    return r * phi - u * phi**3 + zeta

# Parameters
T = 50
phi0 = 0.01

# Baseline (no perturbation)
sol_base = solve_ivp(noogenesis_ode, [0, T], [phi0], args=(1.0, 1.0, 0.0), dense_output=True, rtol=1e-6)

# Perturbed (resonant)
a = 1.02
sol_pert = solve_ivp(noogenesis_ode, [0, T], [phi0], args=(1.0, 1.0, a), dense_output=True, rtol=1e-6)

t = np.linspace(0, T, 1000)
phi_base = sol_base.sol(t)[0]
phi_pert = sol_pert.sol(t)[0]

# Simple t_reach (first time phi > 0.9)
def get_t_reach(t, phi):
    idx = np.where(phi > 0.9)[0]
    return t[idx[0]] if len(idx) > 0 else np.nan

t_reach_base = get_t_reach(t, phi_base)
t_reach_pert = get_t_reach(t, phi_pert)
print(f'Baseline t_reach: {t_reach_base:.2f}')
print(f'Perturbed t_reach: {t_reach_pert:.2f}')
print(f'Compression factor: {t_reach_base / t_reach_pert:.2f}x')

# Plot trajectories
plt.figure(figsize=(10,6))
plt.plot(t, phi_base, label='Baseline (no ζ)', linewidth=2)
plt.plot(t, phi_pert, label='Perturbed (resonant ζ)', linewidth=2)
plt.axhline(0.9, color='gray', linestyle='--', label='Critical threshold (φ>0.9)')
plt.xlabel('Time (arbitrary units)')
plt.ylabel('Order Parameter φ(t)')
plt.title('Noogenesis Dynamics: Baseline vs Retrocausal Perturbation')
plt.legend()
plt.grid(True)
plt.savefig('trajectories.svg', dpi=300, bbox_inches='tight')
plt.close()

# Memetic harvest (simple cumulative)
I_base = np.cumsum(np.maximum(phi_base, 0))
I_pert = np.cumsum(np.maximum(phi_pert, 0))
plt.figure(figsize=(10,6))
plt.plot(t, I_base, label='Baseline', linewidth=2)
plt.plot(t, I_pert, label='Perturbed', linewidth=2)
plt.xlabel('Time')
plt.ylabel('Cumulative Memetic Harvest I(t)')
plt.title('Memetic Insight Accumulation')
plt.legend()
plt.grid(True)
plt.savefig('memetic_harvest.svg', dpi=300, bbox_inches='tight')
plt.close()

print('Figures generated: trajectories.svg, memetic_harvest.svg')
print('Run the script to generate parameter_sweep.svg as well.')