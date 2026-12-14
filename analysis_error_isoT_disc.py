########################################################
# Importations bibliothèques
########################################################
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import json
import sys
from math import factorial
from numpy.polynomial.hermite_e import hermeval

########################################################
# Définition des noms de fichiers/dossiers entrant et sortant
########################################################
filename_simu_infos = "run_info.json"

analysis_folder = sys.argv[1] if len(sys.argv) > 1 else "./"
# Suppose qu'on lance la commande
# python3 analysis_isoT_disc.py _to_trash/higher_lz/576/analysis/ pour pouvoir envoyer au bon endroit les fichiers d'analyse

########################################################
# Récupération des paramètres de la simulation / définition paramètres de l'analyse (paramètre ou métadonnées)
########################################################
with open(os.path.join(analysis_folder, filename_simu_infos), "r") as f:
    run_info = json.load(f)

# paramètres physiques de la simulation 
eps, H, Omega, = run_info["eps"], run_info["H"], run_info["Omega"]
T = 2 * np.pi / Omega

# paramètres numériques de la simulation
t0, lx, ly, lz, pmass, Npart = run_info["t0"], run_info["lx"], run_info["ly"], run_info["lz"], run_info["pmass"], run_info["Npart"]
Mtot = Npart * pmass

print(f"lz = {run_info['lz']}, Npart = {run_info['Npart']}, t0 = {t0:.4f}, eps = {run_info['eps']}")

# Dimensions de la boîte
box = 6 * H
dr = 3 * box / (2 * (lz // 2) * np.sqrt(6))
Lx = 2 * lx * dr
Ly = np.sqrt(3) * ly * dr

# Modes de Hermite et corrections
modes = [1,2,3,4] # by defaut 1 2 3. The Hermite modes whose coefficient decomposition will be plotted
NN = len(modes)  # number of Hermite orders determined 
add_gn = True   # if true add the amplitude correction due to finite nb of particles

########################################################
# Récupération des données de la simulation
########################################################
files = sorted(glob.glob(os.path.join(analysis_folder, "profiles_*.npz")))
N_file = len(files)
# il y a un fichier .npz par analyse, sorted ordonne les fichiers par ordre alphabétique (très important qu'il y ait assez de 0, sinon "dump_10" arrive avant "dump_9" comme 1 est avant 9.

t, rho, z_partics, vz_partics = [], [], [], []

# Rappel: les .npz sont sauvegardés par la ligne
# np.savez(tmp, t=model.get_time(), z=dic["xyz"][:, 2], vxyz=dic["vxyz"], hpart=hpart, rho=rho)
for file in files:
    data_file = np.load(file)
    t           .append(float(  data_file["t"]))
    z_partics   .append(        data_file["z"])
    vz_partics  .append(        data_file["vxyz"][:, 2])
    rho         .append(        data_file["rho"])

# Affichage de l'étendue de la simulation
t = np.array(t)
print(f"{len(files)} analysis read from t = {t[0]:.4f} to t = {t[-1]:.4f}")
N1, N2 = int(10*t[0]/T)/10, int(10*t[-1]/T)/10
print(f"{len(files)} analysis read from {N1} to {N2} orbits")

########################################################
# Calcul des coefficients de Hermite an, dot(an), En et erreur L2 (naïve)
########################################################

nb_iterations = len(t)  # liste[mode, time], for a_n, a_n_th, dot(a_n) and E_n
a_n_t       = np.zeros((NN, nb_iterations))     # le tilde a_n(t) dans le résumé
a_n_th      = np.zeros((NN, nb_iterations))     # la prédiction linéaire de ce coefficient
dot_a_n_t   = np.zeros((NN, nb_iterations))     # le tilde dot(a_n(t)) dans le résumé
E_n_t       = np.zeros((NN, nb_iterations))     # énergie dans nième mode de Hermite

error_L2    = np.zeros(nb_iterations)   # méthode naïve (rho) de détermination de l'erreur L2
error_L2_c  = np.zeros(nb_iterations)   # méthode avec les coefs de détermination de l'erreur L2

for k in range(nb_iterations):    
    zeta    =  z_partics[k] / H
    vz_t    = vz_partics[k]
    
    rho_0   = (Mtot / (Lx * Ly * H * np.sqrt(2 * np.pi)) ) * np.exp(- zeta ** 2 / 2)
    drho_t  = (rho[k] - rho_0) / rho_0 
    drho_th = np.zeros(len(rho_0)) 
    
    for n in range(NN):
        Nmode    = modes[n]
        coefs    = [0] * Nmode + [1] 
        coeffs  = [0] * (Nmode - 1) + [1]
        
        a_n_t[n, k]     = hermeval(zeta, coefs).mean() / factorial(Nmode)
        dot_a_n_t[n,k]  = (vz_t * hermeval(zeta, coeffs)).mean() / (H * factorial(Nmode - 1))
        E_n_t[n,k]      = 0.5 * Npart * pmass * (Omega * H) ** 2 * factorial(Nmode) * (a_n_t[n,k] ** 2 + dot_a_n_t[n,k] ** 2 / (Nmode * Omega ** 2)) # à noter que des perturbations non voulues sur les modes pairs vont donner une énergie perturbative, cette énergie n'est pas écartée afin de ne pas perdre d'information, y compris sur les fluctuations dues à la relaxation "équilibre syst continu --> équilibre SPH".
        
        drho_th  += eps.get(str(Nmode), 0.0) * hermeval(zeta, coefs) * np.sin(np.sqrt(Nmode) * Omega * (t[k] - t0))
    
    error_L2[k] = np.sqrt(np.mean((drho_t - drho_th) ** 2))
        
########################################################      
# correction amplitude coefficients et calcul erreur L2 avec coefs
########################################################
c_n     = a_n_t[:, 0]
g_n     = np.ones(NN)
t_simu  = t - t0

if add_gn:
    zeta0 = z_partics[0] / H
    for n in range(NN):
        Nmode = modes[n]
        coefs = [0] * (Nmode - 1) + [1]
        g_n[n] = np.mean(hermeval(zeta0, coefs) ** 2) / factorial(Nmode - 1)
    
for n in range (NN):
    Nmode = modes[n]
    print(f"mode {Nmode}: a_n(t0) = {c_n[n]:.3e}, g_n = {g_n[n]:.4f}")
    a_n_th[n, :] = c_n[n] + eps.get(str(Nmode), 0.0) * g_n[n] * np.sin(np.sqrt(Nmode) * Omega * t_simu)
    error_L2_c  += (np.sum(factorial(Nmode) * (a_n_t[n, :] - a_n_th[n, :]) ** 2)

error_L2_c = np.sqrt(error_L2_c)    
########################################################
# Tracer / rendu
########################################################
tau_simu = (t - t0) / T       # On normalise le temps par la période keplerienne
tt       = np.linspace(0, tau_simu[-1], 400)

fig, ax = plt.subplots()    
for n in range(NN):
    Nmode = modes[n]
    
    ax.plot(tau_simu, a_n_t[n, :], "o-", ms = 3, label = rf'$\tilde a_{Nmode}$')
    expected = c_n[n] + eps.get(str(Nmode), 0.0) * g_n[n] * np.sin(np.sqrt(Nmode) * Omega * tt * T)    # la simulation physique ne commence qu'à t=t0, *T la prédiction dépendant de la période
    ax.plot(tt, expected, linestyle = ':', label = f'$a_{Nmode}(t)$ linear')    # prediction from linear theory
    
    
    

ax.set_xlabel('t/T (orbits)')
ax.set_ylabel(r'$\tilde a_n(t)$')
ax.set_title(f"Hermite coefficients, lz = {run_info['lz']}")
ax.legend(loc='upper right')
plt.savefig(os.path.join(analysis_folder, "Hermite_coefs.png"), dpi=200)
plt.show()

########################################################
# Proposition de plot de Claude, je préfère mettre tous les modes sur le même graph
########################################################

#tau = Omega * (t - t0) / (2 * np.pi)          # time since t0, in orbits
#tt = np.linspace(0, tau[-1], 400)

#fig, axes = plt.subplots(NN, 1, sharex=True, figsize=(7, 2.2 * NN))
#for n, Nmode in enumerate(modes):
#    ax = axes[n]
#    ax.plot(tau, a_n_t[n], "o-", ms=3, label=rf"$\tilde a_{Nmode}$")
#    expected = c_n[n] + eps.get(str(Nmode), 0.0) * g_n[n] * np.sin(np.sqrt(Nmode) * 2 * np.pi * tt)   # Omega (t - t0) = 2 pi tau
#    ax.plot(tt, expected, ":", label="linear theory")
#    ax.legend(loc="upper right")
#axes[-1].set_xlabel(r"$\Omega (t - t_0) / 2\pi$ (orbits)")
#fig.suptitle(f"Hermite coefficients, lz = {run_info['lz']}")
#fig.tight_layout()
#fig.savefig(os.path.join(analysis_folder, "Hermite_coefs.png"), dpi=200)
#plt.show()



# équations SPH -> psg limite continue : je dois retrouver équation des fluides
# équation des fluides perturbées verticalement rho = rho + dqhor e(i omega t) -> solution ave cpolynomes de l'Hermite (OH qantique)
# cote sph, je perturbe xi en xi + delta x e iwt et je dois tomber sur Hermite + SPH
