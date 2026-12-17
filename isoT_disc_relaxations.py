"""
Same as isoT_disc_relaxation.py but with a loop on the relaxation time
========================

"""


# %%
# Imports
# ------------------------------------------

import json
import os

import numpy as np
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
print("G =", G)

# star / disc parameters        # the potential added is a vertical disc potential for a central mass M, given the box is at mean distance R0 from the star, the vertical acceleration is az = -G*M*z/((R0^2 + z^2)^(3/2)), the gap from the formula used here az = -G*M*z/(R0^2*(R0^2 + z^2)^(1/2)) is of the order of z^2/R0^2 \ sim 1e-3 for H/R0 = 0.005
central_mass = 1.0
R0 = 3.0
H_r_0 = 0.005

# Box
rho_i = 1e-6    # Initial density
# gamma = 1.4     # Adiabatic index - useless for isothermal EOS
H = H_r_0 * R0         # caracteristic heigh (box at r = 3 UA in a disc of h/r = 0.005)
box_H_count = 6  # Number of H in the box height, the box spans from -box to +box in z
box = box_H_count * H

cs = H * np.sqrt(G * central_mass / (R0**3))        # soundspeed, derived from the vertical hydrostatic equilibrium in a disc with scale height H at radius R0 around a central mass M
T = 2 * np.pi * H / cs         # Keplerian orbital period at radius R0, derived from the soundspeed and scale height
gaussian_density = True     # if True, the base density is gaussian in z
triangle_density = False    # if True, the base density is triangular in z, with a maximum at z=0 and 0 density at z=+-2H
                            # if both gaussian_density and triangle_density are False, the base density is uniform in z
relaxation_times_in_T = [00.0, 00.1, 00.2, 00.5, 00.8, 01.0, 02.0, 05.0, 10.0, 15.0, 20.0]  # if not 0, the initial velocity field is set to 0 every small time evolution, so that the system can reequilibrate without introducing spurious velocity perturbations, particularly important if we want to observe the evolution of the system under a small perturbation in speed (below those spurious perturbations)
continue_until_next_kin_max = False  # if True, the simulation will continue until the next maximum of kinetic energy is reached, otherwise it will stop at tend
dt_dump = 2 * T # time between two dumps, only usefull if the initial relaxation is meant to be long

# Resolution (\propto "lattice size with dr=1") + RATIO OF BOX SIZE IN Z VS X/Y !!!!!!
lz = int(os.environ.get("LZ", 72))       # 72 if la variable d'environnement LZ is not set
lx = 12 # int(lz / 4) # 12 by defaut 
ly = 12 # int(lz / 4) # 12 by defaut 
Npart = lx * ly * lz  # number of particles, by default 12*12*72 = 10368
print(f"######## lz = {lz}, Npart = {lx * ly * lz}")

# Scheduler
scheduler_split_val = int(1e7)
scheduler_merge_val = 1

# Artificial viscosity
viscosity_type = "constant"  # "constant" or "varying" or "none"

av_alpha_min = 0.0
av_alpha_max = 1
av_sigma_decay = 0.1

vel_dissipation_eta = 0.00000001 # 5.0

alpha_AV = 0.00001 
alpha_u = 0.00001
beta_AV = 0.00002

C_cour = 0.3
C_force = 0.25

for relaxation_time_in_T in relaxation_times_in_T:
    # Output folders
    density_tag = "gauss" if gaussian_density else ("triangle" if triangle_density else "uniform")
    sim_folder = f"_to_trash/3D_box_PBC_{density_tag}/relax_{relaxation_time_in_T}T_lz_{lz}/"

    dump_folder = sim_folder + "dump/"          
    dump_prefix = dump_folder + "dump_"         

    if shamrock.sys.world_rank() == 0:
        os.makedirs(sim_folder, exist_ok=True)
        os.makedirs(dump_folder, exist_ok=True)
        
    # Test of basic functions
    test_basic_functions = False  # Test some basic functions of the shamrock API


    # %%
    # Derived physical scales and lattice geometry
    # ------------------------------------------

    print("codeu.get('m') / codeu.get('s') =", codeu.get("m") / codeu.get("s"))
    print("codeu.to('m') / codeu.to('s') =", codeu.to("m") / codeu.to("s"))

    lmin = (-(lx // 2), -(ly // 2), -(lz // 2))
    lmax = (lx // 2, ly // 2, lz // 2)  # number of layers in y and z direction must be even for the function get_periodic_hcp_box can work properly, automatic here thanks to //2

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

    # remark on the default dimensions of the box: for lx = ly = 12 and lz = 72
    #           formula	        value(au)	value(H)   value(a=2dr)   with a the distance between two closest neighbors at initialization
    # L_x	    2·lx·dr	        0,1225 au	2,45	    12,0
    # L_y	    √3·ly·dr	    0,1061 au	2,12	    10,4
    # L_z	    (2√6/3)·lz·dr	0,6 au	    12,0	    58.8

    # with periodic boundary conditions, a particle must not see its own image.
    # It is required that L > 2·R_kern·h. With M6 (R_kern = 3, h ≈ 0,89 a),
    # R_kern = 3, h ≈ 0,89 a, so 2·R_kern·h = 5,35 a, while L_y = 10,4 a: factor of 2, it's good !
    # CAUTION /!\, changing the kernel changes the value of R_kern!

    vol_b = (xM - xm) * (yM - ym) * (zM - zm)
    totmass = rho_i * vol_b
    print("#######################")
    print("Total mass :", totmass)


    # %% USEFUL FUNCTIONS
    #------------------------------------------------#
    ###### Relaxation of the system from the initial state (equilibirum of the continuous system) to the SPH equilibrium (discrete system)

    def initial_relaxation(T, dt_dump, relaxation_time_in_T, dt_check = 0.01 * T, i_dump = 0):
        """Zero the velocities at each kinetic-energy maximum; stop at the first reset after `duration`. Also dump every dt_dump."""
        duration = relaxation_time_in_T * T
        t_end = duration
        E_old = 0.0
        since_last_dump = 0.0
        since_last_check = 0.0
        while True:
            step_time = min(dt_dump - since_last_dump, dt_check - since_last_check)
            model.evolve_until(model.get_time() + step_time)
            since_last_dump += step_time
            since_last_check += step_time
            if since_last_dump >= dt_dump:
                i_dump += 1
                model.dump(get_dump_name(i_dump))
                since_last_dump = 0.0
                if not continue_until_next_kin_max: # We don't continue to next kinetic max if not asked to, note that as after the relaxation the velocity field is imposed by the perturbation wanted in the script, the velocity field is kind of reset anyway before perturbation
                    if model.get_time() >= t_end:
                        break
            if since_last_check >= dt_check:
                since_last_check = 0.0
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

    def remap_positions_z_gauss(r):   # lz must be even !!
        x, y, z = r
        z += box / lz
        z = np.sqrt(2) * H * erfinv((z) / box)
        return (x, y, z)

    def remap_positions_z_triangle(r):   # lz must be even !!
        x, y, z = r     # do a triangle here
        z += box / lz   # -72;-71;...;0;...;+71 --> -71.5;...;-0.5;0.5;...;+71.5, more symmetric !
        if z < 0:
            z = (2 * H) * (+ np.sqrt(1 + (z) / (box)) - 1)
        else:
            z = (2 * H) * (- np.sqrt(1 - (z) / (box)) + 1)
        return (x, y, z)


    #------------------------------------------------#

    # %%
    #------------------------------------------------#
    ###### Analysis helpers


    def profile_rho_z():    # density estimation
        pmass = model.get_particle_mass()
        dic = ctx.collect_data()
        hpart = dic["hpart"]
        zpart = dic["xyz"][:, 2]
        rho = pmass * (model.get_hfact() / np.array(hpart)) ** 3
        return zpart, rho * codeu.to("kg") * codeu.to("m") ** (-3) # 

    def profile_vel():
        dic = ctx.collect_data()
        vzpart = dic["vxyz"][:, 2]
        vxpart = dic["vxyz"][:, 0]
        vypart = dic["vxyz"][:, 1]
        return vxpart, vypart, vzpart   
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
        cfg.set_smoothing_length_density_based_neigh_lim(500) # prevent the number of neighboors to explode
        # cfg.add_ext_force_velocity_dissipation(eta=vel_dissipation_eta) # damping of the velocity perturbations, to reach the equilibrium solution faster, not the method used in this script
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
                rho_mid = totmass / (np.sqrt(2 * np.pi) * H * Lx * Ly)   # midplane density of the gaussian distribution in z with same total mass
                rho = rho_mid * np.exp(-z**2 / (2 * H**2))
                return model.get_hfact() * (pmass / rho) ** (1 / 3)

            model.set_field_value_lambda_f64("hpart", h_gauss)
        
        if triangle_density:
            model.remap_positions(remap_positions_z_triangle)
            def h_triangle(r): # approximately initialize the smoothing lenght -> faster to converge
                x, y, z = r
                h_factor_to_be_below = 1.0 #0.9 # if one wants to converge by inferior values, but it seems slower
                hfact = model.get_hfact()
                rho_peak = totmass / (Lx * Ly * 2 * H)          # (triangle de demi-largeur 2H)
                rho = rho_peak * max(1 - abs(z) / (2 * H), 1e-3)
                return h_factor_to_be_below * hfact * (pmass / rho) ** (1 / 3)

            model.set_field_value_lambda_f64("hpart", h_triangle) 
        

    # %%
    #------------------------------------------------#
    ###### DUMP HANDLING


    dump_helper = shamrock.utils.dump.ShamrockDumpHandleHelper(model, dump_prefix)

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
    relaxed_dump_path = os.path.join(sim_folder, "relaxed_state.sham")
    setup_info_path   = os.path.join(sim_folder, "setup_info.json")     # setup_info hold the list of information shared between the simulations where only the perturbation change
    i_dump_last_dump = get_last_dump()

    if os.path.exists(relaxed_dump_path):
        print("Relaxed state already exists, nothing to do:", relaxed_dump_path)    # if the path already exists, it means the dump already exists, nothing to do in this case.
    else:                                                                           # In other case...
        i_dump_last_dump = get_last_dump()
        if i_dump_last_dump is not None:
            model.load_from_dump(get_dump_name(i_dump_last_dump))                   # ... The simulation continues where it stopped
        else:
            i_dump_last_dump = 0
            setup_model()                                                           # ... Or a new model is initialized
            model.dump(get_dump_name(0))

        if relaxation_time_in_T > 0:
            initial_relaxation(T, dt_dump, relaxation_time_in_T, dt_check=0.01 * T, i_dump=i_dump_last_dump)

        model.dump(relaxed_dump_path)
        if shamrock.sys.world_rank() == 0:
            pmass = model.get_particle_mass()
            setup_info = {"lx": lx, "ly": ly, "lz": lz, "Npart": Npart, "H": H, "cs": cs, "Omega": cs / H, "T": T,
                        "relaxation_time_in_T": relaxation_time_in_T, "t_relaxed": model.get_time(), "viscosity_type": viscosity_type, "pmass": pmass}
            with open(setup_info_path, "w") as f:
                json.dump(setup_info, f, indent=4)


    # sloaching -> loraine Held & Ogilvie 2026
    # passer sur les GPUs, collect data force le passage sur CPUs