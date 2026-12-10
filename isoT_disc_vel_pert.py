"""
3D box with gaussian density in z with PBC in x, y and z.
velocity perturbation according to Hermite polynomial in z
Goal : study evolution of the modes in homogeneous system in x and y and gaussian density / linear force in z (vertical disc potential)
========================

"""


# %%
# Imports
# ------------------------------------------

import json
import os

import numpy as np
from scipy.special import erfinv
from numpy.polynomial.hermite_e import hermeval
import shamrock
from shamrock import NeighCacheStrategy

# %%
# Shamrock initialization
# ------------------------------------------

shamrock.enable_experimental_features()

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(0)
    shamrock.sys.init("0:0")

# %%
# Use shamrock documentation style for matplotlib
# ------------------------------------------

shamrock.matplotlib.set_shamrock_mpl_style()

# %%
# Define simulation parameters and unit system
# ------------------------------------------

si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=sicte.year(),
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)
G = ucte.G()
print("G =", G)

# star / disc parameters        # the potential added is a vertical disc potential for a central mass M, given the box is at mean distance R0 from the star, the vertical acceleration is az = -G*M*z/((R0^2 + z^2)^(3/2)), the gap from the formula used here az = -G*M*z/(R0^2*(R0^2 + z^2)^(1/2)) is of the order of z^2/R0^2 \ sim 1e-3 for H/R0 = 0.005
central_mass = 1.0
R0 = 3.0
H_r_0 = 0.005

# Box
rho_i = 1e-6    # Initial density
# gamma = 1.4     # Adiabatic index - inutile quand EOS isotherme
H = H_r_0 * R0         # Hauteur caractéristique, est entendu que la boîte se situe à r = 3 UA dans un disque de h/r = 0.005
box_H_count = 6  # Number of H in the box height, the box spans from -box to +box in z
box = box_H_count * H

eps = {1: 0.02, 3: 0.01}                 # amplitude de chaque mode de Hermite (en densité), on préfère les modes impairs La relaxation parasite part d'un état symétrique en z, donc elle ne peut exciter que des modes pairs (2, 4, …). Les modes impairs n'en reçoivent qu'une part, par couplage non linéaire, et restent propres. En plus, le mode 1 est un test exact du code : c'est le mouvement du centre de masse. SPH conserve exactement la quantité de mouvement (les forces de pression internes s'annulent deux à deux), donc z_cm'' = −Ω²·z_cm exactement, à la correction anharmonique d'environ 10⁻³ près. ã₁ doit suivre 0,02·sin(Ω(t − t₀)) presque parfaitement.
vel_pert = True  # si True, penser à remplir le tableau eps avec les amplitudes des modes densité (même si la perturbation est injectée en vitesse)
cs = H * np.sqrt(G * central_mass / (R0**3))        # soundspeed, derived from the vertical hydrostatic equilibrium in a disc with scale height H at radius R0 around a central mass M
T = 2 * np.pi * H / cs         # Keplerian orbital period at radius R0, derived from the soundspeed and scale height
gaussian_density = True     # if True, the base density is gaussian in z
triangle_density = False    # if True, the base density is triangular in z, with a maximum at z=0 and 0 density at z=+-2H
                            # if both gaussian_density and triangle_density are False, the base density is uniform in z
initial_convergence_to_equilibrium_time_in_T = 2  # if not 0, the initial velocity field is set to 0 every small time evolution, so that the system can reequilibrate without introducing spurious velocity perturbations, particularly important if we want to observe the evolution of the system under a small perturbation in speed (below those spurious perturbations)
iniT = initial_convergence_to_equilibrium_time_in_T # pour que la condition soit moins lourde à écrire dans le nom du dossier de sauvegarde
# Resolution (\propto "lattice size with dr=1") + RATIO OF BOX SIZE IN Z VS X/Y !!!!!!
lz = int(os.environ.get("LZ", 72))       # 72 if la variable d'environnement LZ is not set
lx = int(lz / 4) # 12 by defaut 
ly = int(lz / 4) # 12 by defaut 
Npart = lx * ly * lz  # number of particles, by default 12*12*72 = 10368
print(f"######## lz = {lz}, Npart = {lx * ly * lz}")

N_analysis = 20  # number of analysis to do during the simulation, by default int(10 * 2 pi), roughly 10 orbits at R0
save_dump_every = 10  # save a dump every save_dump_every analyses, by default 6
dt_analysis_in_T = 1.0 / 10.0  # time between two analysis plots, by default 1/10
tend = N_analysis * dt_analysis_in_T * T + 1e-5 # by default, correspond by default to 10 orbits at R0
do_on_the_fly_analysis = False  # spare time and space if shamrock analysis is not wanted. Ne reste que les profils de densité et vitesse en z, qui sont sauvegardés dans des fichiers json et les tracers de barycentre, ..., grandeurs globales

# Scheduler
scheduler_split_val = int(1e7)
scheduler_merge_val = 1

# Artificial viscosity
viscosity_type = "None"  # "constant" or "varying" or "none"

av_alpha_min = 0.0
av_alpha_max = 1
av_sigma_decay = 0.1

vel_dissipation_eta = 0.00000001 # 5.0

alpha_AV = 0.00001 
alpha_u = 0.00001
beta_AV = 0.00002

C_cour = 0.3
C_force = 0.25

# Output folders
eps_tag = "_".join(f"{k}-{v}" for k, v in eps.items())          # "1-0.02_3-0.01"
density_tag = "gauss" if gaussian_density else ("triangle" if triangle_density else "uniform")
sim_folder = f"_to_trash/3D_box_PBC_{density_tag}/relax_{iniT}T_lz_{lz}/eps_{eps_tag}/"

dump_folder = sim_folder + "dump/"          # so here "...sink_{Npart}/dump/"
analysis_folder = sim_folder + "analysis/"  # so here "...{Npart}/analysis/"
plot_folder = analysis_folder + "plots/"    # so here "...{Npart}/analysis/plots/"
vtk_folder = analysis_folder + "vtk/"       # so here "...{Npart}/analysis/vtk/"

dump_prefix = dump_folder + "dump_"         # so here "...{Npart}/dump/dump_", prefix is a poor choice, only the inde i_dump will be added

if shamrock.sys.world_rank() == 0:
    os.makedirs(sim_folder, exist_ok=True)
    os.makedirs(dump_folder, exist_ok=True)
    os.makedirs(analysis_folder, exist_ok=True)
    os.makedirs(plot_folder, exist_ok=True)
    os.makedirs(vtk_folder, exist_ok=True)


# Test of basic functions
test_basic_functions = False  # Test some basic functions of the shamrock API


# %%
# Derived physical scales and lattice geometry
# ------------------------------------------

print("codeu.get('m') / codeu.get('s') =", codeu.get("m") / codeu.get("s"))
print("codeu.to('m') / codeu.to('s') =", codeu.to("m") / codeu.to("s"))
# imprime la conversion à faire pour passer des unités du code aux m/s (I guess...)

lmin = (-(lx // 2), -(ly // 2), -(lz // 2))
lmax = (lx // 2, ly // 2, lz // 2)  # il faut que le nombre de couches en y et z soit pair pour que la fonction get_periodic_hcp_box fonctionne correctement, c'est automatique ici avec le //2

dr = 3 * box / (2 * (lz // 2) * np.sqrt(6)) # as for a hcp lattice, the distance between 2 layers in z is dz = 2*sqrt(6)/3 * dr, there are here 2 * (lz // 2) layers in z, and the box height is 2 * box (from -box to +box)
(xm, ym, zm), (xM, yM, zM) = shamrock.math.get_periodic_hcp_box(dr, lmin, lmax)
print(f"hcp lattice generated : xm = {xm}, ym = {ym}, zm = {zm}, xM = {xM}, yM = {yM}, zM = {zM}")

bmin = (xm, ym, zm)
bmax = (xM, yM, zM)

aspect_xy = (xM - xm) / (yM - ym)   # usefull for the analysis modules
aspect_xz = (xM - xm) / (zM - zm)
aspect_yz = (yM - ym) / (zM - zm)

Lx = xM - xm
Ly = yM - ym
Lz = zM - zm

# remarque sur les dimensions pas défaut de la boîte : pour lx = ly = 12 et lz = 72
#           formule	        valeur(au)	valeur(H)   valeur(a=2dr)   avec a la distance entre deux plus proches voisins à l'initialisation
# L_x	    2·lx·dr	        0,1225 au	2,45	    12,0
# L_y	    √3·ly·dr	    0,1061 au	2,12	    10,4
# L_z	    (2√6/3)·lz·dr	0,6 au	    12,0	    58.8

# en périodique, une particule ne doit pas voir sa propre image. 
# Il faut L > 2·R_kern·h. En M6 (R_kern = 3, h ≈ 0,89 a), 
# cela donne 5,35 a, contre L_y = 10,4 a : marge d'un facteur 2, c'est bon.
# attention, changer de kernel change la valeur de R_kern !

vol_b = (xM - xm) * (yM - ym) * (zM - zm)
totmass = rho_i * vol_b
print("#######################")
print("Total mass :", totmass)


# %% USEFUL FUNCTIONS
#------------------------------------------------#
###### Relaxation of the system from the initial state (equilibirum of the continuous system) to the SPH equilibrium (discrete system)

def initial_relaxation(T, initial_convergence_to_equilibrium_time_in_T = 5, dt_check = 0.01 * T):
    """Zero the velocities at each kinetic-energy maximum; stop at the first reset after `duration`."""
    duration = initial_convergence_to_equilibrium_time_in_T * T
    t_end = model.get_time() + duration
    E_old = 0.0
    while True:
        model.evolve_until(model.get_time() + dt_check)
        E_new = shamrock.model_sph.analysisEnergyKinetic(model=model).get_kinetic_energy()
        print(f"relaxation: t = {model.get_time():.3f} / {t_end:.3f}, Ekin = {E_new:.3e}")
        if E_new < E_old:          # a maximum has just been passed
            model.set_field_value_lambda_f64_3("vxyz", lambda r: (0, 0, 0))
            E_old = 0.0
            if model.get_time() >= t_end:
                break
        else:
            E_old = E_new

#------------------------------------------------#


#------------------------------------------------#
###### Initial conditions

def remap_positions_z_gauss(r):   # ATTENTION, lz doit être pair pour que la formule ci-dessou soit valable !!
    x, y, z = r
    z += box / lz
    z = np.sqrt(2) * H * erfinv((z) / box)
    return (x, y, z)

def remap_positions_z_triangle(r):   # ATTENTION, lz doit être pair pour que la formule ci-dessou soit valable !!
    x, y, z = r     # do a triangle here
    z += box / lz   # on passe de -72;-71;...;0;...;+71 à -71.5;...;-0.5;0.5;...;+71.5, bien symétrique comme ça, en rajoutant un demi intervalle 
    if z < 0:
        z = (2 * H) * (+ np.sqrt(1 + (z) / (box)) - 1)
    else:
        z = (2 * H) * (- np.sqrt(1 - (z) / (box)) + 1)
    return (x, y, z)


#------------------------------------------------#

# %%
#------------------------------------------------#
###### Analysis helpers


def load_data_from_json(filename, key):
    """Helper to load analysis data from a JSON file."""
    filepath = os.path.join(analysis_folder, filename)
    with open(filepath, "r") as fp:
        data = json.load(fp)[key]
    t = [d["t"] for d in data]
    values = [d[key] for d in data]
    return t, values

def profile_rho_z():    # avec hpart cette fois, donc on bénificie d'une meilleure précision puisque l'estimation de la densité est faite par SPH et pas par histogramme (on bénificie de la précision de la fonction noyau utilisée)
    pmass = model.get_particle_mass()
    dic = ctx.collect_data()
    hpart = dic["hpart"]
    zpart = dic["xyz"][:, 2]
    rho = pmass * (model.get_hfact() / np.array(hpart)) ** 3
    return zpart, rho * codeu.to("kg") * codeu.to("m") ** (-3) # Renvoie donc 2 listes : la première contient les positions selon z, la deuxième les densités estimées au niveau des particules SPH

def profile_vel():
    dic = ctx.collect_data()
    vzpart = dic["vxyz"][:, 2]
    vxpart = dic["vxyz"][:, 0]
    vypart = dic["vxyz"][:, 1]
    return vxpart, vypart, vzpart   # Renvoie 3 listes correspondant aux trois composantes cartésiennes de la vitesse
# %%
#------------------------------------------------#
###### CONTEXT, PATCH, MODEL = SETUP

ctx = shamrock.Context()
ctx.pdata_layout_new()

model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M6")   # here is chosen the precision for the vector, f64_3 means 64 bits float and 3 components (x, y, z) for the vectors, M4, M6, M8 are the B-spline kernels of order 4, 6, 8. C2, C4, C6 are the Wendland kernels of order 2, 4, 6. The B-spline kernels are more accurate but less stable than the Wendland kernels.
# Always make sure if you load a former simulation to use the same kernel !
#------------------------------------------------#


def setup_model():
    cfg = model.gen_default_config()
    if viscosity_type == "constant":
        cfg.set_artif_viscosity_ConstantDisc(alpha_u=alpha_u, alpha_AV=alpha_AV, beta_AV=beta_AV)
    elif viscosity_type == "none"   :
        cfg.set_artif_viscosity_None()
    else :
        cfg.set_artif_viscosity_VaryingCD10(
            alpha_min=av_alpha_min,
            alpha_max=av_alpha_max,
            sigma_decay=av_sigma_decay,
            alpha_u=alpha_u,
            beta_AV=beta_AV,
        )
    cfg.set_neigh_cache_strategy(NeighCacheStrategy.SingleStage)
    cfg.set_show_cfl_detail(True)
    cfg.set_boundary_periodic()
    cfg.set_units(codeu)
    cfg.set_eos_isothermal(cs)
    cfg.print_status()
    cfg.add_ext_force_vertical_disc_potential(central_mass=central_mass, R0=R0)
    cfg.set_smoothing_length_density_based_neigh_lim(500) # garde fou contre les nombres de voisins qui explosent, ne devrait pas être nécessaire ici comme on adapte h au départ mais on le garde au cas où !
    # cfg.add_ext_force_velocity_dissipation(eta=vel_dissipation_eta) # damping of the velocity perturbations, to reach the equilibrium solution faster
    model.set_solver_config(cfg)

    model.set_cfl_cour(C_cour)
    model.set_cfl_force(C_force)

    model.init_scheduler(scheduler_split_val, scheduler_merge_val)

    model.resize_simulation_box(bmin, bmax)

    setup = model.get_setup()
    gen = setup.make_generator_lattice_hcp(dr, bmin, bmax)  # create the vector of particles positions in a hcp lattice with spacing between nearest neighboors of 2*dr , in the box defined by bmin and bmax
    setup.apply_setup(gen, insert_step=scheduler_split_val)

    pmass = model.total_mass_to_part_mass(totmass)
    model.set_particle_mass(pmass)
    print("Current part mass :", pmass)
    print("#######################")
    print("Total mass particules :", lx * ly * lz * model.get_particle_mass())




    if gaussian_density:
        model.remap_positions(remap_positions_z_gauss)
        def h_gauss(r):
            x, y, z = r
            rho_mid = totmass / (np.sqrt(2 * np.pi) * H * Lx * Ly)   # densité au plan moyen, même masse
            rho = rho_mid * np.exp(-z**2 / (2 * H**2))
            return model.get_hfact() * (pmass / rho) ** (1 / 3)

        model.set_field_value_lambda_f64("hpart", h_gauss)
    
    if triangle_density:
        model.remap_positions(remap_positions_z_triangle)
        def h_triangle(r): # initialise approximativement la smoothing length
            x, y, z = r
            h_factor_to_be_below = 1.0 #0.9 # la convergence de la longueur de lissage est plus rapide par valeurs inférieures, mais restons plus proche possible de l'exactitude pour l'instant
            hfact = model.get_hfact()
            rho_peak = totmass / (Lx * Ly * 2 * H)          # (triangle de demi-largeur 2H)
            rho = rho_peak * max(1 - abs(z) / (2 * H), 1e-3)
            return h_factor_to_be_below * hfact * (pmass / rho) ** (1 / 3)

        model.set_field_value_lambda_f64("hpart", h_triangle) 

    if initial_convergence_to_equilibrium_time_in_T > 0:
        initial_relaxation(T, initial_convergence_to_equilibrium_time_in_T = initial_convergence_to_equilibrium_time_in_T, dt_check = 0.01 * T)
    

    if vel_pert:

        # put the density modes here with small amplitude {mode_number: small_amplitude}
        

        def pert_func(r):
            x, y, z = r
            vz = 0
            for k,v in eps.items():
                vz += v * cs * np.sqrt(k) * hermeval(z / H, [0] * (k - 1) + [1])  # General analytical expression for velocity perturbation using Hermite polynomial, note that eps are the amplitudes of the density perturbations 
            return (0, 0, vz)   
        
        model.set_field_value_lambda_f64_3("vxyz", pert_func)   # SET A VELOCITY FIELD !!!!!!!
    
    save_profiles(0)   # vérifier l'état du système, éventuellement juste après relaxation + perturbation en vitesse

# %%
#------------------------------------------------#
###### ANALYSIS

def save_analysis_data(filename, key, value, ianalysis):
    """Helper to save analaysis data to a json file, with the analysis index as key"""
    if shamrock.sys.world_rank() == 0:
        filepath = os.path.join(analysis_folder, filename)
        try:
            with open (filepath, "r") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):       # 
            # @@@ those are types of errors (classes d'exceptions)
            # @@@ try: reads the block of code, if an error is raised in the block, Python interrupts the execution of the block and see if the error is of one of the types listed in the except clause.
            # @@@ if the error is in the list, the except block is executed, if not the error is raised and the program stops
            data = {key: []}
        data[key] = data[key][:ianalysis]   # On jette tout ce qu'il y a après ianalysis puis on append, de cette façon si le script est repris à partir d'un dump, on ne garde que les analyses jusqu'à ianalysis et on écrase les suivantes, pour que les indices ianalysis restent cohérents.
        data[key].append({"t": model.get_time(), key: value})
        tmp = filepath + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=4)
        os.replace(tmp, filepath)       # idée de Claude, on appelle ça écriture atomique, ça permet d'éviter d'avoir un fichier corrompu si le programme est interrompu pendant l'écriture du fichier ou si l'utilisateur essaie de lire le fichier pendant l'écriture, on écrit dans un fichier temporaire puis on remplace l'ancien fichier par le nouveau, c'est atomique donc soit l'ancien fichier est là, soit le nouveau est là, jamais un fichier corrompu

def save_profiles(ianalysis):
    """Save the particle data of one snapshot in its own .npz file."""
    dic = ctx.collect_data()                      # one call: z and v of the same particles, same order
    if shamrock.sys.world_rank() == 0:
        hpart = np.asarray(dic["hpart"])
        rho = model.get_particle_mass() * (model.get_hfact() / hpart) ** 3   # code units
        tmp = os.path.join(analysis_folder, "tmp_snapshot.npz")
        np.savez(tmp, t=model.get_time(), z=dic["xyz"][:, 2], vxyz=dic["vxyz"], hpart=hpart, rho=rho)
        os.replace(tmp, os.path.join(analysis_folder, f"profiles_{ianalysis:05}.npz"))

print("Try to load analysis modules")   # loading analysis modules...
from shamrock.utils.analysis import (
    AnalysisHelper,
    ColumnDensityPlot,
    ColumnParticleCount,
    PerfHistory,
    SliceDensityPlot,
    SliceDiffVthetaProfile,
    SliceDtPart,
    SliceVzPlot,
    VerticalShearGradient,
)
print("Analysis modules loaded !")

#------------------------------------------------#
face_on_render_kwargs = {   # defining the parameters for the rendering
    "x_unit": "au",
    "y_unit": "au",
    "time_unit": "year",
    "x_label": "x",
    "y_label": "y",
}

sink_params = {
    "sink_scale_factor": 1,
    "sink_color": "green",
    "sink_linewidth": 1,
    "sink_fill": False,
}
# aspect ratios defined earlier will be used here

#------------------------------------------------#
render_modules_dic = {} # store all the possible rendering functions
L_plan = max(Lx, Ly)

# density integrated along the z axis in the xy plan
render_modules_dic["column_density_plot_z"] = ColumnDensityPlot(
    model, ext_r=L_plan * 1.1, nx=int(1024 * aspect_xy), ny=1024,
    ex=(1, 0, 0), ey=(0, 1, 0), center=(0, 0, 0),
    analysis_folder=analysis_folder, analysis_prefix="rho_integ_along_z",
)
# density integrated along the y axis in the xz plan
render_modules_dic["column_density_plot_y"] = ColumnDensityPlot(
    model, ext_r=Lz * 1.1, nx=int(1024 * aspect_xz), ny=1024,
    ex=(1, 0, 0), ey=(0, 0, 1), center=(0, 0, 0),
    analysis_folder=analysis_folder, analysis_prefix="rho_integ_along_y",
)
render_modules_dic["slice_density_plot"] = SliceDensityPlot(
    model, ext_r=L_plan * 1.1 / aspect_xy, nx=1920, ny=1080,
    ex=(1, 0, 0), ey=(0, 0, 1), center=(0, 0, 0),
    analysis_folder=analysis_folder, analysis_prefix="rho_slice",
)
render_modules_dic["slice_vz_plot"] = SliceVzPlot(
    model, ext_r=L_plan * 1.1 / aspect_xy, nx=1920, ny=1080,
    ex=(1, 0, 0), ey=(0, 0, 1), center=(0, 0, 0),
    analysis_folder=analysis_folder, analysis_prefix="v_z_slice",
    do_normalization=True,
)
# render_modules_dic["slice_diff_vtheta_profile"] = SliceDiffVthetaProfile(
#     model, ext_r=L_plan * 0.5 / aspect_xy, nx=1920, ny=1080,
#     ex=(1, 0, 0), ey=(0, 0, 1), center=((rin + rout) / 2, 0, 0),
#     analysis_folder=analysis_folder, analysis_prefix="relative_azy_velocity_slice",
#     velocity_profile=kep_profile,
#     do_normalization=True, min_normalization=1e-9,
# )
# render_modules_dic["vertical_shear_gradient"] = VerticalShearGradient(
#     model, ext_r=L_plan * 0.5 / aspect_xy, nx=1920, ny=1080,
#     ex=(1, 0, 0), ey=(0, 0, 1), center=((rin + rout) / 2, 0, 0),
#     analysis_folder=analysis_folder, analysis_prefix="vertical_shear_gradient_slice",
#     do_normalization=True, min_normalization=1e-9,
# )
# render_modules_dic["slice_dt_part"] = SliceDtPart(
#     model, ext_r=L_plan * 0.5 / aspect_xy, nx=1920, ny=1080,
#     ex=(1, 0, 0), ey=(0, 0, 1), center=((rin + rout) / 2, 0, 0),
#     analysis_folder=analysis_folder, analysis_prefix="dt_part_slice",
# )
render_modules_dic["column_particle_count"] = ColumnParticleCount(
    model, ext_r=L_plan * 1.5, nx=1024, ny=1024,
    ex=(1, 0, 0), ey=(0, 1, 0), center=(0, 0, 0),
    analysis_folder=analysis_folder, analysis_prefix="particle_count",
)

#---------------------------------------------------------#
render_args_dic = {}    # store the default arguments for all the possible rendering functions
render_args_dic["column_density_plot_z"] = {
    **face_on_render_kwargs,
    "field_unit": "kg.m^-2",
    "field_label": "$\\int \\rho \\, \\mathrm{{d}} z$",
    "vmin": 1,
    "vmax": 1e4,
    "norm": "log",
    **sink_params,
}
render_args_dic["column_density_plot_y"] = {
    **face_on_render_kwargs,
    "field_unit": "kg.m^-2",
    "field_label": "$\\int \\rho \\, \\mathrm{{d}} y$",
    "vmin": 1,
    "vmax": 1e4,
    "norm": "log",
    **sink_params,
}
render_args_dic["slice_density_plot"] = {
    **face_on_render_kwargs,
    "field_unit": "kg.m^-3",
    "field_label": "$\\rho$",
    "vmin": 1e-10,
    "vmax": 1e-6,
    "norm": "log",
    **sink_params,
}
render_args_dic["slice_vz_plot"] = {
    **face_on_render_kwargs,
    "field_unit": "m.s^-1",
    "field_label": "$\\mathrm{v}_z$",
    "cmap": "seismic",
    "cmap_bad_color": "white",
    "vmin": -300,
    "vmax": 300,
    **sink_params,
}
# render_args_dic["slice_diff_vtheta_profile"] = {
#     **face_on_render_kwargs,
#     "field_unit": "m.s^-1",
#     "field_label": "$\\mathrm{v}_{\\theta} - v_k$",
#     "cmap": "seismic",
#     "cmap_bad_color": "white",
#     "vmin": -300,
#     "vmax": 300,
#     **sink_params,
# }
# render_args_dic["vertical_shear_gradient"] = {
#     **face_on_render_kwargs,
#     "field_unit": "yr^-1",
#     "field_label": "${{\\partial R \\Omega}}/{{\\partial z}}$",
#     "cmap": "seismic",
#     "cmap_bad_color": "white",
#     "vmin": -1,
#     "vmax": 1,
#     **sink_params,
# }
# render_args_dic["slice_dt_part"] = {
#     **face_on_render_kwargs,
#     "field_unit": "year",
#     "field_label": "$\\Delta t$",
#     "vmin": 1e-4,
#     "vmax": 1,
#     "norm": "log",
#     "contour_list": [1e-4, 1e-3, 1e-2, 1e-1, 1],
#     **sink_params,
# }
render_args_dic["column_particle_count"] = {
    **face_on_render_kwargs,
    "field_unit": None,
    "field_label": "$\\int \\frac{1}{h_\\mathrm{part}} \\, \\mathrm{{d}} z$",
    "vmin": 1,
    "vmax": 1e2,
    "norm": "log",
    "contour_list": [1, 10, 100, 1000],
    **sink_params,
}

list_of_used_modules = [    # chosing the modules used during the analysis, remember to specify on_the_fly_analysis=True
    "column_density_plot_z",
    "column_density_plot_y",
    #"slice_density_plot",
    #"slice_vz_plot",
    #"slice_diff_vtheta_profile",
    #"vertical_shear_gradient",
    #"slice_dt_part",
    #"column_particle_count",
]       

#---------------------------------------------------------#

def analysis(ianalysis, do_on_the_fly_analysis=True):
    print(f"Analysis {ianalysis} at t = {model.get_time()}")
    barycenter, disc_mass = shamrock.model_sph.analysisBarycenter(model=model).get_barycenter()
    total_momentum = shamrock.model_sph.analysisTotalMomentum(model=model).get_total_momentum()
    angular_momentum = shamrock.model_sph.analysisAngularMomentum(model=model).get_angular_momentum()
    potential_energy = shamrock.model_sph.analysisEnergyPotential(model=model).get_potential_energy()
    kinetic_energy = shamrock.model_sph.analysisEnergyKinetic(model=model).get_kinetic_energy()

    print("@@@@@@@@ save analysis")
    save_analysis_data("barycenter.json", "barycenter", barycenter, ianalysis)
    save_analysis_data("disc_mass.json", "disc_mass", disc_mass, ianalysis)
    save_analysis_data("total_momentum.json", "total_momentum", total_momentum, ianalysis)
    save_analysis_data("angular_momentum.json", "angular_momentum", angular_momentum, ianalysis)
    save_analysis_data("potential_energy.json", "potential_energy", potential_energy, ianalysis)
    save_analysis_data("kinetic_energy.json", "kinetic_energy", kinetic_energy, ianalysis)


    if do_on_the_fly_analysis:        # temporaire, je le laisse si jamais je veux copier à nouveau le dictionnaire d'analyse du script run_R1_disc_sink.py
        for module_name in list_of_used_modules:
            module = render_modules_dic[module_name]
            module_arg = render_args_dic[module_name]
            module.analysis_save(ianalysis)

# %%
#------------------------------------------------#
###### DUMP HANDLING

# must be after model creation (as rely on it) and before the simulation loop (as there is on the fly analysis)

dump_helper = shamrock.utils.dump.ShamrockDumpHandleHelper(model, dump_prefix)

def get_dump_name_vtk(i_dump):
    return vtk_folder + f"{i_dump:05}" + ".vtk"
def get_dump_name(i_dump):
    return dump_prefix + f"{i_dump:05}" + ".sham"


def get_last_dump():
    import glob

    res = glob.glob(dump_prefix + "*.sham")

    num_max = -1

    for f in res:
        try:
            dump_num = int(f[len(dump_prefix) : -5])
            if dump_num > num_max:
                num_max = dump_num
        except:
            pass

    if num_max == -1:
        return None
    else:
        return num_max


# %%
# Run simulation
# ------------------------------------------

run_info_path = os.path.join(analysis_folder, "run_info.json")
i_dump_last_dump = get_last_dump()

if i_dump_last_dump is not None:
    model.load_from_dump(get_dump_name(i_dump_last_dump))    # load the last dump if it exists, in this case the simulation will resume from the last dump found
    with open(run_info_path, "r") as f:
        t0 = json.load(f)["t0"]  # get the duration of the perturbation applied to the system initially
else:       # if no dump is found, the simulation will start from scratch, and the disc will be generated from the parameters defined above
    i_dump_last_dump = 0
    setup_model()
    t0 = model.get_time()  # get the current time of the simulation, will be used to compute the times of the next analyses
    if shamrock.sys.world_rank() == 0:   
        run_info = {"lz": lz, "Npart": Npart, "H": H, "cs": cs, "Omega": cs / H, "T": T,"relaxation_time_in_T": iniT, "t0": t0,"eps": {str(k): v for k, v in eps.items()}}
        with open(run_info_path, "w") as f:
            json.dump(run_info, f, indent=4)
    model.dump(get_dump_name(0))

i_dump = i_dump_last_dump

model.solver_logs_reset_cumulated_step_time()
# @@@ the solver have 2 coutners, one for the cumulated time of computation ...
model.solver_logs_reset_step_count()
# @@@ ... and another for the number of steps done since the last reset.
# @@@ Combination of the 2 allows to compute the average time per step since the last reset.

tdumps = [t0 + i * T * dt_analysis_in_T for i in range(i_dump_last_dump + 1, N_analysis + 1)]


print("tstart = {}".format(t0))

analysis(i_dump, do_on_the_fly_analysis)


if test_basic_functions:
    ctx.pdata_layout_print()
    model.get_solver_dot_graph()
    model.get_solver_tex()
    model.get_patch_transform()

for t in tdumps:  # loop over the list of times to dump the simulation state
    i_dump += 1  # increment the dump index
    model.evolve_until(t)  # evolve the simulation to the next time in the list

    if i_dump % save_dump_every == 0:  # save the dump every save_dump_every analyses
        model.do_vtk_dump(get_dump_name_vtk(i_dump), True)
        model.dump(get_dump_name(i_dump))  # dump the current state of the simulation to a file

    
    analysis(i_dump, do_on_the_fly_analysis)  # do the analysis of the current state of the simulation
    save_profiles(i_dump)  # save the profile of density in z to a npz file
#------------------------------------------------#
###### PLOT GENERATION (.png)
if do_on_the_fly_analysis:
    for module_name in list_of_used_modules:
        render_modules_dic[module_name].render_all(**render_args_dic[module_name])
#------------------------------------------------#