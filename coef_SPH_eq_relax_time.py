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
# Listes des coefficients initiaux et des temps de relaxation pour la comparaison
########################################################
all_c_n = []
all_d_n = []
all_t0  = []

########################################################
# Définition des noms de fichiers/dossiers entrant et sortant
########################################################
# ce qui suit suppose qu'on lance la commande
# python3 coef_SPH_eq_relax_time.py /home/alf/Shamrock/build/_to_trash/3D_box_PBC_gauss/
base_folder = sys.argv[1] if len(sys.argv) > 1 else "./"
sim_folders = glob.glob(os.path.join(base_folder, "relax_*64"))

for sim_folder in sim_folders:
    run_info_path   = os.path.join(sim_folder, "eps_1-0.0/analysis/run_info.json")
    analysis_folder = os.path.join(sim_folder, "eps_1-0.0/analysis/")

########################################################
# Récupération des paramètres de la simulation / définition paramètres de l'analyse (paramètre ou métadonnées)
########################################################
    with open(run_info_path, "r") as info_file:
        run_info = json.load(info_file)

    # paramètres physiques de la simulation 
    eps, H, Omega, = run_info["eps"], run_info["H"], run_info["Omega"]
    T = 2 * np.pi / Omega
    cs = H * Omega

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
    modes = [1,2,3,4,6,8,10] # by defaut 1 2 3 4 and 6. The Hermite modes whose coefficient decomposition will be plotted. The more modes, the most precise the decomposition of the initial state, so the more precise all the study that come after
    NN = len(modes)  # number of Hermite orders determined

    ########################################################
    # Récupération des données de la simulation
    ########################################################
    files_init = glob.glob(os.path.join(analysis_folder, "profiles_00000.npz"))
    # il y a un fichier .npz par analyse, sorted ordonne les fichiers par ordre alphabétique (très important qu'il y ait assez de 0, sinon "dump_10" arrive avant "dump_9" comme 1 est avant 9.

    list_t0, rho0, z_partics0, vz_partics0 = [], [], [], []
    for file_init in files_init:
        data_file0  = np.load(file_init)
        list_t0      .append(float(  data_file0["t"]))
        z_partics0   .append(        data_file0["z"])
        vz_partics0  .append(        data_file0["vxyz"][:, 2])
        rho0         .append(        data_file0["rho"])

    
    # Calcul des coefficients an et dot(an) à l'instant initial.
    
    a_n_ini     = np.zeros(NN)      #      a_n(0) = c_n (dans le résumé)
    dot_a_n_ini = np.zeros(NN)      # dot(a_n)(0) = d_n
    
    zeta0 = z_partics0[0] / H
    vz_ini= vz_partics0[0]    
    for n in range(NN):
        Nmode   = modes [n]
        coefs   = [0] * Nmode + [1] 
        coeffs  = [0] * (Nmode - 1) + [1]
        
        a_n_ini[n]      = hermeval(zeta0, coefs).mean() / factorial(Nmode)
        dot_a_n_ini[n]  = (vz_ini * hermeval(zeta0, coeffs)).mean() / (H * factorial(Nmode - 1))
    
    c_n = a_n_ini
    d_n = dot_a_n_ini
    
    all_c_n.append(a_n_ini)
    all_d_n.append(dot_a_n_ini)
    all_t0 .append(t0)


    
########################################################
# Plot
########################################################
fig, ax = plt.subplots()
print(all_c_n)
all_c_n = np.asarray(all_c_n)
for n in range(NN):
    Nmode = modes[n]
    ax.scatter(all_t0, all_c_n[:, n], linestyle = ':', label = f"mode {Nmode}")

ax.set_xlabel('relaxation time t0')
ax.set_ylabel('initial coefficients c_n')
ax.legend()
ax.set_title('Evolution de la décomposition de l etat initial sur les polynomes de Hermite')

plt.show()


#_all_c_n = np.zeros(NN
#for c_n_s in all_c_n:
#    _all_c_n.append(c_n_
