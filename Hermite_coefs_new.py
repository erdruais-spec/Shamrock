import os
import numpy as np
import matplotlib.pyplot as plt
import json
from math import factorial
from numpy.polynomial.hermite_e import hermeval

filename_rho = "rho_profile_z.json"
filename_vel = "vel_profile.json"
filename_pert = "perturbation.json"
analysis_folder = "./"
folder_out = "./profiles/"      # rajouter plus tard pour afficher les profils dedans, pas que celui de densité
os.makedirs(folder_out, exist_ok = True)

def load_data_from_json(filename, key):
    """Helper to load analysis data from a JSON file (tolerates a file truncated while being written)."""
    filepath = os.path.join(analysis_folder, filename)
    with open(filepath, "r") as fp:
        s = fp.read()
    try:
        data = json.loads(s)[key]
    except json.JSONDecodeError:
        # with indent=4, each snapshot ends with a line "        }" (8 spaces):
        # cut after the last complete snapshot and close the list and the dictionary
        cut = s.rfind("\n        }")
        data = json.loads(s[:cut] + "\n        }\n    ]\n}")[key]
        print(f"{filename}: truncated file, {len(data)} complete snapshots read")
    t = [d["t"] for d in data]
    values = [d[key] for d in data]
    return t, values
    
t, rho_profile_z = load_data_from_json(filename_rho, "rho_profile_z")
_, vel_profile = load_data_from_json(filename_vel, "vel_profile")
_, perturbation = load_data_from_json(filename_pert, "perturbation")

t0, eps = perturbation[0]["t0"], perturbation[0]["eps"]

H = 0.015
Omega = np.sqrt(4 * np.pi**2 * 1.0 / 3.0**3)
modes = [1,2,3,4] # by defaut 1 2 3
NN = len(modes)  # number of Hermite orders determined 
c_n = np.zeros(NN)  # va contenir la liste des coefficients de Hermite du profil à l'instant initial
add_gn = True   # if true add the correction due to finite nb of particles

initial_time        = t0        # il correspond au premier truc écrit dans le json, mais ne vaut pas 0, car il y a eu la relaxation avant !
initial_profile_rho = rho_profile_z[0]
initial_profile_vel = vel_profile[0]

z0                  = initial_profile_rho['z']     #rho_profile_z["z"]
rho0                = initial_profile_rho['rho']   #rho_profile_z["rho"]
vx0                 = initial_profile_vel['vx']
vy0                 = initial_profile_vel['vy']
vz0                 = initial_profile_vel['vz']

print(len(z0))
Npart = len(z0)

for n in range(NN):
    Nmode = modes[n]
    coefs = [0] * Nmode + [1]
    zeta0 = np.asarray(z0) / H
    c_n[n] = hermeval(zeta0, coefs).mean() / factorial(Nmode)    # correspond donc aux coefficients de Hermite du profil de densité à l'instant initial (tilde a_n(t0) dans le résumé)
    print(f"coef Hermite {Nmode} = ", c_n[n])

nb_iterations = len(t)
a_n_t = np.zeros((NN, nb_iterations))     # le tilde a_n(t) dans le résumé

for k in range(nb_iterations):    
    profile = rho_profile_z[k]
    time    = t[k]
    z       = profile['z']
    
    for n in range(NN):
        Nmode = modes[n]
        coefs = [0] * Nmode + [1]
        zeta = np.asarray(z) / H
        a_n_t[n, k] = hermeval(zeta, coefs).mean() / factorial(Nmode)

    
fig, ax = plt.subplots()    
for n in range(NN):
    Nmode = modes[n]
    ax.plot(t, a_n_t[n, :], label = rf'$\tilde a_{Nmode}$')
    tt = np.linspace(t[0], t[-1], 300)
    g_n = 1.0   # correction, won't be applied if add_gn = False
    if add_gn:
        coefs_gn = [0] * (Nmode - 1) + [1]
        g_n = (hermeval(zeta0, coefs_gn) ** 2).mean() / factorial(Nmode - 1)
        print(f"modification pour le coefficient {Nmode}: ", g_n)
    expected = c_n[n] + eps.get(str(Nmode), 0.0) * g_n * np.sin(np.sqrt(Nmode) * Omega * (tt - t0))    # la simulation physique ne commence qu'à t=t0, c'est à dire après la dissipation
    ax.plot(tt, expected, linestyle = ':', label = f'$a_{Nmode}(t)$ linear')    # prediction from linear theory
# expecteddd = a_n_t[1, :] * a_n_t[1, :] / 2.    # to see if non linearity can have a significant impact
# ax.plot(t, expecteddd, linestyle = ':', color = 'pink', label = "non linearity")
ax.set_xlabel('time (t)')
ax.set_ylabel(r'$\tilde a_n(t)$')
ax.set_title('Time evolution of modes of the perturbation')
ax.legend(loc='upper right')
plt.savefig('Hermite_coefs.png', dpi=200)
plt.show()


# stretchmap sur un triangle qui descend jusqu'à 2H, et même masse totale. comme ça on est pas trop éloignés de l'état d'équilibre.
# passer à splash

# équations SPH -> psg limite continue : je dois retrouver équation des fluides
# équation des fluides perturbées verticalement rho = rho + dqhor e(i omega t) -> solution ave cpolynomes de l'Hermite (OH qantique)
# cote sph, je perturbe xi en xi + delta x e iwt et je dois tomber sur Hermite + SPH
