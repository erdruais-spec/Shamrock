"""
3D box constant or gaussian density in z with PBC in x and y.
========================

"""

# sphinx_gallery_multi_image = "single"

# %%
# Imports
# ------------------------------------------

#test ajd, distrib aléa, particules de masse constante, réarrangement en un pas de temps

import json
import os

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
from scipy.linalg import solve_banded
from scipy.special import erfinv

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
c = ucte.c()

# star / disc parameters        # the potential added is a vertical disc potential for a central mass M, given the box is at mean distance R0 from the star, the vertical acceleration is az = -G*M*z/(R0^2)sqrt((R0^2 + z^2))
central_mass = 1.0
R0 = 3.0
H_r_0 = 0.005

# Box
rho_i = 1e-6    # Initial density
# gamma = 1.4     # Adiabatic index - inutile quand EOS isotherme
H = H_r_0 * R0         # Hauteur caractéristique, est entendu que la boîte se situe à r=1 dans un disque de h/r=0.05
box_H_count = 6  # Number of H in the box height, the box spans from -box to +box in z
box = box_H_count * H
random_vel_pert = False  # add a small vecolity pertubation to fasten the setup
cs = H * np.sqrt(G * central_mass / (R0**3))        # vitesse caractéristique, est entendu que la boîte se situe à r=1 dans un disque de h/r=0.05
T = H / cs         # temps caractéristique, analyse dimensionnelle
gaussian_density = False  # if True, the density is gaussian in z, else it is uniform


# Resolution (\propto "lattice size with dr=1") + RATIO OF BOX SIZE IN Z VS X/Y !!!!!!
lx = 12
ly = 12
lz = 72

N_first_analysis = 50
N_analysis = 50  # number of analysis to do during the simulation, by default 30
save_dump_every = 12  # save a dump every save_dump_every analyses, by default 6
dt_analysis_in_T = 1.0/3.0  # time between two analysis plots, by default 1/3
tend = N_analysis * dt_analysis_in_T * T + 1e-5 # by default, correspond by default to 10 orbits at r=1

# Scheduler
scheduler_split_val = int(1e9)
scheduler_merge_val = 1

# Artificial viscosity
av_alpha_min = 0.0
av_alpha_max = 1
av_sigma_decay = 0.1

vel_dissipation_eta = 0.00000001 # 5.0

constant_viscosity = True
if constant_viscosity:
    alpha_AV = 0.00001 # strong coef of visc so the discrepancy from eq will be damped quickly
alpha_u = 0.00001
beta_AV = 0.00002


# CFL (before dust injection)
cfl_cour_setup = 0.25
cfl_force_setup = 0.25

C_cour = 0.3
C_force = 0.25

# Output folders
sim_folder = f"_to_trash/3D_box_PBC_first_analysis/"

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
test_basic_functions = True  # Test some basic functions of the shamrock API

# Plotting
cmap = "plasma"
dpi = 250

# %%
# Derived physical scales and lattice geometry
# ------------------------------------------

print("codeu.get('m') / codeu.get('s') =", codeu.get("m") / codeu.get("s"))
print("codeu.to('m') / codeu.to('s') =", codeu.to("m") / codeu.to("s"))
# imprime la conversion à faire pour passer des unités du code aux m/s (I guess...)

print(f"cs = {cs}")
print(f"H = {H}")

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

# remarque sur les dimensions pas défaut de la boîte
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
print("Total mass :", totmass)

pmass = -1

# %%
#------------------------------------------------#
###### Initial conditions


def scaling_rho(r, gaussian_density):
    x, y, z = r

    densite = 1 
    if gaussian_density:
        densite *= np.exp(-(z**2) / (2 * H * H)) / (np.sqrt(2 * np.pi * H * H))     
    return densite


def func_rho(r):
    return rho_i * scaling_rho(r, gaussian_density)


def remap_positions_z_gauss(r):   # ATTENTION, lz doit être pair pour que la formule ci-dessou soit valable !!
    x, y, z = r
    z += box / lz
    z = np.sqrt(2) * H * erfinv((z) / box)
    return (x, y, z)

def remap_positions_z(r):   # ATTENTION, lz doit être pair pour que la formule ci-dessou soit valable !!
    x, y, z = r     # do a triangle here
    z += box / lz   # on passe de -72;-71;...;0;...;+71 à -71.5;...;-0.5;0.5;...;+71.5, bien symétrique comme ça, en rajoutant un demi intervalle 
    if z < 0:
        z = (2 * H) * (+ np.sqrt(1 + (z) / (box)) - 1)
    else:
        z = (2 * H) * (- np.sqrt(1 - (z) / (box)) + 1)
    return (x, y, z)


#------------ IA suggestion (pas fan) -----------------#
# tri_half_width = np.sqrt(6) * H   # demi-largeur a du triangle (voir ci-dessous)

# def remap_positions_z(r):
#     x, y, z = r
#     dz_layer = Lz / lz                      # = 2*box/lz
#     u = (z - zm + 0.5 * dz_layer) / Lz      # centres des couches -> u ∈ (0,1), symétrique
#     a = tri_half_width
#     if u < 0.5:
#         z = a * (np.sqrt(2 * u) - 1)
#     else:
#         z = a * (1 - np.sqrt(2 * (1 - u)))
#     return (x, y, z)


# def uint_g(r):
#     rho_g = func_rho(r)
#     P = rho_g * cs * cs / gamma
#     return P / ((gamma - 1) * rho_g)
#------- fin de la suggestion IA -----------------#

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


def get_max_rho():
    pmass = model.get_particle_mass()
    hfact = model.get_hfact()
    dic = ctx.collect_data()    # COLECTER POSITIONS, VITESSES (AUTRE ?) DES PARTICULES !!!!!!!!
    hpart = dic["hpart"]
    rho = pmass * (hfact / np.array(hpart)) ** 3
    to_dens = codeu.to("kg") * codeu.to("m") ** -3
    return rho.max() * to_dens


def get_max_v():
    dic = ctx.collect_data()
    v = dic["vxyz"]
    vnorms = np.linalg.norm(v, axis=1)
    return vnorms.max()

def profile_rho_z_histo():    # !!!!!! On peut récupérer les infos qu'on donne aux particules SPH initialement dans le setup, via ctx.collect_data() !!!! à partir de là c'est facile de visualiser / tracer / calculer des choses !!

    nbins_z = 30
    z_edges = np.linspace(zm, zM, nbins_z + 1)
    area    = (xM - xm) * (yM - ym)
    dz      = z_edges[1] - z_edges[0]

    dic = ctx.collect_data()    # dictionnaire contenant notamment les positions des particules
    z_partics = dic["xyz"][:, 2]        # pour chaque particule, on récupère la coordonnée z
    counts, _ = np.histogram(z_partics, bins=z_edges)   # on compte combien de particules se trouvent dans chaque tranche (entre z_edges[i] et z_edges[i+1]), le _ aurait ici contenu les frontières des intervalles
    return 0.5 * (z_edges[1:] + z_edges[:-1]), counts * model.get_particle_mass() / (area * dz) # à l'altitude z=0.5*(z_edges[i]+z_edges[i+1]), on a une densité de masse rho = (nombre de particules dans l'intervalle)*masse_particule/(volume de l'intervalle) = counts[i]*pmass/(area*dz)

def profile_rho_z():    # avec hpart cette fois, donc on bénificie d'une meilleure précision puisque l'estimation de la densité est faite par SPH et pas par histogramme (on bénificie de la précision de la fonction noyau utilisée)
    pmass = model.get_particle_mass()
    dic = ctx.collect_data()
    hpart = dic["hpart"]
    zpart = dic["xyz"][:, 2]
    rho = pmass * (model.get_hfact() / np.array(hpart)) ** 3
    return zpart, rho * codeu.to("kg") * codeu.to("m") ** (-3)  # On renvoie donc deux listes : la première contient les positions selon z, la deuxième les densités estimées au niveau des particules SPH
# %%
###### PLOT
# ------------------------------------------




# %%
#------------------------------------------------#
###### CONTEXT, PATCH, MODEL = SETUP

ctx = shamrock.Context()
ctx.pdata_layout_new()

model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M6")   # here is chosen the precision for the vector, f64_3 means 64 bits float and 3 components (x, y, z) for the vectors, M4, M6, M8 are the B-spline kernels of order 4, 6, 8. C2, C4, C6 are the Wendland kernels of order 2, 4, 6. The B-spline kernels are more accurate but less stable than the Wendland kernels.
# Always make sure if you load a former simulation to use the same kernel !
#------------------------------------------------#


def setup_model():
    global bmin, bmax

    cfg = model.gen_default_config()
    if constant_viscosity:
        cfg.set_artif_viscosity_ConstantDisc(alpha_u=alpha_u, alpha_AV=alpha_AV, beta_AV=beta_AV)
    if not constant_viscosity:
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
    cfg.set_smoothing_length_density_based_neigh_lim(500)
    # cfg.add_ext_force_velocity_dissipation(eta=vel_dissipation_eta) # damping of the velocity perturbations, to reach the equilibrium solution faster
    model.set_solver_config(cfg)

    model.init_scheduler(scheduler_split_val, scheduler_merge_val)

    model.resize_simulation_box(bmin, bmax)

    setup = model.get_setup()
    gen = setup.make_generator_lattice_hcp(dr, bmin, bmax)  # create the vector of particles positions in a hcp lattice with spacing 2*dr (nearest neighboors), in the box defined by bmin and bmax
    setup.apply_setup(gen, insert_step=scheduler_split_val)

    pmass = model.total_mass_to_part_mass(totmass)
    model.set_particle_mass(pmass)
    print("Current part mass :", pmass)

    # model.remap_positions(remap_positions_z) # later, when the zprofile density will be different from uniform 
    # model.set_field_value_lambda_f64("uint", uint_g) # maybe later, for now isothermal EOS
    # model.set_field_value_lambda_f64_3("vxyz", vel_pert_func)   # set a velocity field, perturbation to help the system reorganize faster (but then, one must add dissipation at first and remove it later, to let the "physical" simulation begin, this artificial dissipation would otherwise damp the physical evolution of the system)
    model.remap_positions(remap_positions_z)
    

    def h_triangle(r): # initialise approximativement la smoothing length
        x, y, z = r
        h_factor_to_be_below = 0.9 # la convergence de la longueur de lissage est plus rapide par valeurs inférieures
        hfact = model.get_hfact()
        rho_peak = totmass / (Lx * Ly * 2 * H)          # (triangle de demi-largeur 2H)
        rho = rho_peak * max(1 - abs(z) / (2 * H), 1e-3)
        return h_factor_to_be_below * hfact * (pmass / rho) ** (1 / 3)

    model.set_field_value_lambda_f64("hpart", h_triangle)

    
    for k in range(N_first_analysis): # see what is happening during the first timesteps
        save_profile_rho_z(k)
        model.timestep()  # do a timestep to update the density and the smoothing length, as they are used in the analysis
    
    
    
    
    # not used but let here as an example of how to set a field value with a lambda function
    # if random_vel_pert:
    #     rng = np.random.default_rng(42)

    #     ampl = dr / t_orb
    #     print(f"random velocity perturbation amplitude = {ampl}")

    #     def pert_func(r):
    #         return tuple(rng.uniform(-ampl, ampl, size=3))

    #     model.set_field_value_lambda_f64_3("vxyz", pert_func)   # SET A VELOCITY FIELD !!!!!!!

    # model.set_cfl_cour(cfl_cour_setup)
    # model.set_cfl_force(cfl_force_setup)

    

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
        with open(filepath, "w") as f:
            json.dump(data, f, indent=4)

def save_profile_rho_z_histo(ianalysis):  # enregistre dans un json le profil de densité en z
    z, rho = profile_rho_z_histo()
    save_analysis_data("rho_profile_z_histo.json", "rho_profile_z", {"z": z.tolist(), "rho": rho.tolist()}, ianalysis)    # .tolist convertit un np.array en liste (pour pouvoir le sérialiser en json)

def save_profile_rho_z(ianalysis):  # enregistre dans un json le profil de densité en z
    z, rho = profile_rho_z()
    save_analysis_data("rho_profile_z.json", "rho_profile_z", {"z": z.tolist(), "rho": rho.tolist()}, ianalysis)    # .tolist convertit un np.array en liste (pour pouvoir le sérialiser en json)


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

    sinks = model.get_sinks() # unsued here, but should one wants to add sinks...
    save_analysis_data("sinks.json", "sinks", sinks, ianalysis)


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

i_dump_last_dump = get_last_dump()

if i_dump_last_dump is not None:
    model.load_from_dump(get_dump_name(i_dump_last_dump))    # load the last dump if it exists, in this case the simulation will resume from the last dump found
else:       # if no dump is found, the simulation will start from scratch, and the disc will be generated from the parameters defined above
    i_dump_last_dump = 0
    setup_model()

pmass = model.get_particle_mass()

i_dump = i_dump_last_dump
tdumps = [(i * T * dt_analysis_in_T) for i in range (i_dump_last_dump + 1, N_analysis + 1)]

model.solver_logs_reset_cumulated_step_time()
# @@@ the solver have 2 coutners, one for the cumulated time of computation ...
model.solver_logs_reset_step_count()
# @@@ ... and another for the number of steps done since the last reset.
# @@@ Combination of the 2 allows to compute the average time per step since the last reset.
t_start = model.get_time()  # get the current time of the simulation

print("tstart = {}".format(t_start))

analysis(i_dump)    # 


if test_basic_functions:
    ctx.pdata_layout_print()
    model.get_solver_dot_graph()
    model.get_solver_tex()
    model.get_patch_transform()
for t in tdumps:  # loop over the list of times to dump the simulation state
    i_dump += 1  # increment the dump index
    model.evolve_until(t)  # evolve the simulation to the next time in the list
    # model.timestep()  # to be sure we are not dt away from the target time # removed because evolve_until already does the timestep to reach the target time, the final time is anyway 1e-5 away from the target time, which is enough for the analysis to be done at the right time
    if i_dump % save_dump_every == 0:  # save the dump every save_dump_every analyses
        model.do_vtk_dump(get_dump_name_vtk(i_dump), True)
        model.dump(get_dump_name(i_dump))  # dump the current state of the simulation to a file
    analysis(i_dump)  # do the analysis of the current state of the simulation
    save_profile_rho_z_histo(i_dump)  # save the profile of density in z to a json file
    save_profile_rho_z(i_dump + N_first_analysis)  # save the profile of density in z to a json file, +1 because a first analysis was done just after the remapping of the positions
#------------------------------------------------#
###### PLOT GENERATION (.png)

for module_name in list_of_used_modules:
    render_modules_dic[module_name].render_all(**render_args_dic[module_name])

#------------------------------------------------#

