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
# Listes des erreurs pour la comparaison
########################################################
moys_err_L2     = []
moys_err_L2_c   = []
norm_eps        = []       # will hold the "relevant amplitude", that is sqrt( eps^2[n] * n! )
norm_eps_sq     = []    # same but squared
norm_eps_inv    = []

########################################################
# Définition des noms de fichiers/dossiers entrant et sortant
########################################################
# ce qui suit suppose qu'on lance la commande
# python3 analysis_error_isoT_disc.py /home/alf/Shamrock/build/_to_trash/3D_box_PBC_gauss/relax_{T_relax_ini_in_T}T_lz_{lz}/
base_folder = sys.argv[1] if len(sys.argv) > 1 else "./"
sim_folders = glob.glob(os.path.join(base_folder, "eps_*"))

for sim_folder in sim_folders:
    run_info_path   = os.path.join(sim_folder, "analysis/run_info.json")
    analysis_folder = os.path.join(sim_folder, "analysis/")
# Suppose qu'on lance la commande
# python3 analysis_error_isoT_disc.py dans le dossier relax_{T_relax_ini_in_T}T_lz_{lz}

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
    add_gn = False   # if true add the amplitude correction due to finite nb of particles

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
    t_simu  = t - t0    # temps physique, jusqu'à t0 on relaxe le système pour se rapprocher de l'équilibre SPH
    print(f"{len(files)} analysis read from t = {t[0]:.4f} to t = {t[-1]:.4f}")
    N1, N2 = int(10*t[0]/T)/10, int(10*t[-1]/T)/10
    print(f"{len(files)} analysis read from {N1} to {N2} orbits")
    
    # Calcul des coefficients an et dot(an) à l'instant initial: si évolution linéaire, la détermination de ces coefficients détermine l'état exact du système à tout insntant ultérieur.
    # Il ne restent donc que les NL et les erreurs SPH, rien d'autre. On devrait donc converger à petit eps vers les erreurs SPH (supposant que la perturbation lié au relicat de 
    # la relaxation de l'état d'équilibre du système continu vers l'état d'équilibre SPH soit suffisamment faible pour rester linéaire.
    
    z_ini   =  z_partics[0]
    vz_ini  = vz_partics[0]
    rho_ini =        rho[0]
    zeta0   =  z_partics[0] / H
    
    a_n_ini     = np.zeros(NN)      #      a_n(0) = c_n (dans le résumé)
    dot_a_n_ini = np.zeros(NN)      # dot(a_n)(0) = d_n
    
    for n in range(NN):
        Nmode   = modes [n]
        coefs   = [0] * Nmode + [1] 
        coeffs  = [0] * (Nmode - 1) + [1]
        
        a_n_ini[n]      = hermeval(zeta0, coefs).mean() / factorial(Nmode)
        dot_a_n_ini[n]  = (vz_ini * hermeval(zeta0, coeffs)).mean() / (H * factorial(Nmode - 1))
    
    c_n = a_n_ini
    d_n = dot_a_n_ini
    g_n = np.ones(NN)
    # l'évolution théorique de \delta\rho / \rho = W est alors (terme c0 nul)
    # W(\zeta,t) = \sum_n c_n \cos \sqrt(n)\Omega t He_n(\zeta) + \sum_n d_n/(\sqrt(n)*c_s)\sin(\sqrt(n)\Omega t) He_n(\zeta)

    if add_gn:
        for n in range(NN):
            Nmode = modes[n]
            coefs = [0] * (Nmode - 1) + [1]
            g_n[n] = np.mean(hermeval(zeta0, coefs) ** 2) / factorial(Nmode - 1)

    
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
        drho_th2= np.zeros(len(rho_0))
        
        drho_injected = np.zeros(len(rho_0)) 
        
        for n in range(NN):
            Nmode    = modes[n]
            coefs    = [0] * Nmode + [1] 
            coeffs   = [0] * (Nmode - 1) + [1]
            
            a_n_t[n, k]     = hermeval(zeta, coefs).mean() / factorial(Nmode)
            dot_a_n_t[n,k]  = (vz_t * hermeval(zeta, coeffs)).mean() / (H * factorial(Nmode - 1))
            E_n_t[n,k]      = 0.5 * Npart * pmass * (Omega * H) ** 2 * factorial(Nmode) * (a_n_t[n,k] ** 2 + dot_a_n_t[n,k] ** 2 / (Nmode * Omega ** 2)) # à noter que des perturbations non voulues sur les modes pairs vont donner une énergie perturbative, cette énergie n'est pas écartée afin de ne pas perdre d'information, y compris sur les fluctuations dues à la relaxation "équilibre syst continu --> équilibre SPH".
            
            drho_injected  += eps.get(str(Nmode), 0.0) * hermeval(zeta, coefs) * np.sin(np.sqrt(Nmode) * Omega * (t[k] - t0))
            drho_th2       += hermeval(zeta, coefs) * (c_n[n] * np.cos(np.sqrt(Nmode) * Omega * (t[k]-t0)) + d_n[n] / (Omega * np.sqrt(Nmode)) * np.sin(np.sqrt(Nmode) * Omega * (t[k] - t0))) * g_n[n]
            drho_th        += hermeval(zeta, coefs) * (c_n[n] + d_n[n] / (Omega * np.sqrt(Nmode)) * np.sin(np.sqrt(Nmode) * Omega * (t[k] - t0))) * g_n[n]
        
        high_zeta = 1e4
        cap_high_zeta = np.abs(zeta) < high_zeta
        error_L2[k] = np.sqrt(np.mean( ((drho_t[cap_high_zeta] - drho_th[cap_high_zeta]) ** 2)))
        
        if k-1000 == nb_iterations//2 :
            fig, ax = plt.subplots()
            
            rho_test =       rho[k]
            z_test   = z_partics[k]
            rho_th   = drho_th * rho_0 + rho_0
            
            order = np.argsort(z_test)
            
            ax.plot(z_test[order], rho_th[order], ':', ms=1,  label = 'rho_th')
            ax.plot(z_test[order], rho_test[order], 'x', ms=2, label = 'rho_mes')
            ax.legend()
            plt.savefig(os.path.join(base_folder, f"test{eps}.png"), dpi=200)
            plt.show()
            plt.close()
            
    ########################################################      
    # correction amplitude coefficients et calcul erreur L2 avec coefs
    ########################################################
    
    # Coefficient pour normalisation des erreurs par l'amplitude de la perturbation
    coef_norm = 0

    for n in range (NN):
        Nmode = modes[n]
        print(f"mode {Nmode}: a_n(t0) = {c_n[n]:.3e}, g_n = {g_n[n]:.4f}")
        a_n_th[n, :] = g_n[n] * c_n[n] + d_n[n] / (Omega * np.sqrt(Nmode)) * np.sin(np.sqrt(Nmode) * Omega * (t - t0))
        error_L2_c  += factorial(Nmode) * (a_n_t[n, :] - a_n_th[n, :]) ** 2
        coef_norm   += factorial(Nmode) * ((c_n[n]) ** 2 + (d_n[n] / (Omega * np.sqrt(Nmode))) ** 2)

    error_L2_c  = np.sqrt(error_L2_c)
    coef_norm   = np.sqrt(coef_norm)
    
    norm_eps    .append(coef_norm)      ############################### line reused each for iteration in the loop
    norm_eps_sq .append(coef_norm ** 2)
    norm_eps_inv.append(1 / coef_norm)

    if False: #coef_norm != 0:
        error_L2_c  /= coef_norm
        error_L2    /= coef_norm
    
    moys_err_L2_c.append(np.mean(error_L2_c))
    moys_err_L2.append(np.mean(error_L2))        #instead of mean
    ########################################################
    # Tracer / rendu
    ########################################################
    # Temps normalisé et temps avec beaucoup de points pour les tracers théoriques
    tau_simu = (t - t0) / T       # On normalise le temps par la période keplerienne
    tt       = np.linspace(0, tau_simu[-1], 400)

    # Coefficients a_n et comparaison avec évolution linéaire
    fig, ax = plt.subplots()    
    for n in range(NN):
        Nmode = modes[n]
        
        ax.plot(tau_simu, a_n_t[n, :], "o-", ms = 3, label = rf'$\tilde a_{Nmode}$')
        expected = g_n[n] * c_n[n] + d_n[n] / (Omega * np.sqrt(Nmode)) * np.sin(np.sqrt(Nmode) * Omega * tt * T)    # la simulation physique ne commence qu'à t=t0, *T la prédiction dépendant de la période
        ax.plot(tt, expected, linestyle = ':', label = f'$a_{Nmode}(t)$ linear')    # prediction from linear theory

    ax.set_xlabel('t/T (orbits)')
    ax.set_ylabel(r'$\tilde a_n(t)$')
    ax.set_title(f"Hermite coefficients, lz = {run_info['lz']}")
    ax.legend(loc='upper right')
    plt.savefig(os.path.join(analysis_folder, "Hermite_coefs.png"), dpi=200)
    #plt.show()
    plt.close()

    # Energie En et comparaison avec évolution linéaire
    fig, ax = plt.subplots()

    E_n_0 = E_n_t[:, 0]

    for n in range(NN):
        Nmode = modes[n]
        
        ax.plot(tau_simu, E_n_t[n, :], "o-", ms = 3, label = rf'$E_{Nmode}$')
        expected = E_n_0[n] * np.ones_like(tt)
        ax.plot(tt, expected, linestyle = ':', label = f'$E_{Nmode}(t)$ linear')    # prediction from linear theory
        
    ax.set_xlabel('t/T (orbits)')
    ax.set_ylabel(r'$E_n(t)$')
    ax.set_title(f"Energy repartition in Hermite modes, lz = {run_info['lz']}")
    ax.legend(loc='upper right')
    plt.savefig(os.path.join(analysis_folder, "Hermite_coefs_energies.png"), dpi=200)
    #plt.show()
    plt.close()


    # Erreurs L2 naïve et coefficients
    fig, ax = plt.subplots()

    ax.plot(tau_simu, error_L2_c, "o-", ms = 3, label = rf'Error $L_2$ with $a_n$')
    ax.plot(tau_simu, error_L2, "o-", ms = 3, label = rf'Error $L_2$ with density')
        
    ax.set_xlabel('t/T (orbits)')
    ax.set_ylabel(r'$Error(t)$')
    ax.set_title(f"Evolution of error to linear evolution, lz = {run_info['lz']}")
    ax.legend(loc='upper right')
    plt.savefig(os.path.join(analysis_folder, "Hermite_coefs_errors.png"), dpi=200)
    #plt.show()
    plt.close()

fig, ax = plt.subplots()
ax.plot(norm_eps, moys_err_L2,   'o', label = "density based")
ax.plot(norm_eps, moys_err_L2_c, 'x', label = "coefficient based")
ax.set_xlabel('amplitude perturbation')
ax.set_ylabel('normalized L2 error')
ax.set_title(f"Normalized error as a function of perturbation amplitude \n after {t0:.3f} relaxation time and for {Npart} particles")
ax.legend()
plt.savefig(os.path.join(base_folder, "L2_error_epss.png"), dpi=200)
plt.show()
plt.close()

eps_min = np.min(norm_eps)
eps_max = np.max(norm_eps)

eps_min_idx = np.argmin(norm_eps)
eps_max_idx = np.argmax(norm_eps)

err_min = moys_err_L2[eps_min_idx]
err_max = moys_err_L2[eps_max_idx]

all_eps = np.geomspace(eps_min, eps_max, 400)

cst_err = err_min * (all_eps / eps_min) ** (-1)
NL_err  = err_max * (all_eps / eps_max) ** (11./3.)

mask = NL_err > 0.1

fig, ax = plt.subplots()
ax.plot(norm_eps, moys_err_L2,   'o', label = "density based")
ax.plot(all_eps, cst_err, linestyle = ':', label =  "low eps error")

ax.plot(all_eps[mask], NL_err[mask] , linestyle = ':', label = "high eps error")
ax.plot(norm_eps, moys_err_L2_c, 'x', label = "coefficient based")
ax.set_xlabel('amplitude perturbation')
ax.set_ylabel('normalized L2 error')
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_title(f"Normalized error as a function of perturbation amplitude \n after {t0:.3f} relaxation time and for {Npart} particles logscale")
ax.legend()
plt.savefig(os.path.join(base_folder, "L2_error_epss_log.png"), dpi=200)
plt.show()
plt.close()

#fig, ax = plt.subplots()
#ax.plot(norm_eps_sq, moys_err_L2,   'o', label = "density based")
#ax.set_xlabel('amplitude perturbation squared')
#ax.set_ylabel('normalized L2 error')
#ax.set_title(f"Normalized error as a function of squared perturbation amplitude")
#ax.legend()
#plt.show()
#plt.savefig(os.path.join(base_folder, "L2_error_NL_eps.png"), dpi=200)
#plt.close

#fig, ax = plt.subplots()
#ax.plot(norm_eps_inv, moys_err_L2,   'o', label = "density based")
#ax.set_xlabel('one over amplitude perturbation')
#ax.set_ylabel('normalized L2 error')
#ax.set_title(f"Normalized error as a function of one over perturbation amplitude")
#ax.legend()
#plt.show()
#plt.savefig(os.path.join(base_folder, "L2_error_noise_eps.png"), dpi=200)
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
    
    
# NEXT STEP TODO TODO TODO
# now that all the analysis are done, compare them on the same graph !
# the first goal here, was to study the error as a function of epsilon, letsgo do so !!
# Claude's idea :

# summary = []                                   # before the loop

    # at the end of the loop body:
 #   summary.append({"amp": coef_norm, "err_c_final": error_L2_c[-1], "err_c_max": error_L2_c.max(),
 #                   "err_rho_final": error_L2[-1]})

# after the loop:
#summary.sort(key=lambda s: s["amp"])
#amp = [s["amp"] for s in summary]
#fig, ax = plt.subplots()
#ax.loglog(amp, [s["err_c_final"] for s in summary], "o-", label=r"$L_2$ with $a_n$ (final)")
#ax.loglog(amp, [s["err_rho_final"] for s in summary], "s-", label=r"$L_2$ with density (final)")
#ax.set_xlabel(r"perturbation amplitude $\sqrt{\sum n!\,(\varepsilon_n g_n)^2}$")
#ax.set_ylabel("relative $L_2$ error"); ax.legend()
#fig.savefig(os.path.join(base_folder, "error_vs_eps.png"), dpi=200)
#plt.close()
