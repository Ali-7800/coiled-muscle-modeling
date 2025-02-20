import numpy as np
import os
from elastica import *
from coiled_muscle_modeling import *

# how the muscle is constrained
constrain_settings_dict = {
    "isometric_test": False,
    "isobaric_test": True,
    "constrain_start_time": 0.0,
}

# what external forcing it is experiencing
forcing_settings_dict = {
    "force_mag": 25.0,
    "desired_muscle_strain": 1.0,
    "start_force_direction": np.array([0.0, 0.0, -1.0]),
    "end_force_direction": np.array([0.0, 0.0, 1.0]),
    "ramp_up_time": 1.0,
    "forcing_start_time": 0.0,
}

# how is it actuated
actuation_settings_dict = {
    "actuation": False,
    "actuation_duration": 6.0,
    "start_time": 0.0,
}

# self contact settings
self_contact_settings_dict = {
    "self_contact": False,
    "contact_radius_ratio": 1 / 10,
    "k_val": 1e1,
    "nu": 0.0,
    "k_repulsive_val": 1e2,
    "separation_distance": 1e-6,
    "decay_factor": 2.5e-4,
}


#final paper
fiber_connection_settings_dict = {
    "connection_range": 1,
    "k_val_list": [0.1*1.5e2, 0.1*1.5e2],
    "nu": 0.0,
    "k_repulsive_val": 1e1,
    "friction_coefficient": 5e-1,
    "velocity_damping_coefficient": 1e5,
    "separation_distance_list": [5e-4, 3.58e-4],
    "decay_factor_list": [2.5e-5, 2.5e-7],
}

#final robot paper
fiber_connection_settings_dict = {
    "connection_range": 1,
    "k_val_list": [0*1.5e2, 0*1.5e2],
    "nu": 0.0,
    "k_repulsive_val": 0*1e1,
    "friction_coefficient": 5e-1,
    "velocity_damping_coefficient": 1e5,
    "separation_distance_list": [5e-4, 3.58e-4],
    "decay_factor_list": [2.5e-5, 2.5e-7],
}


# convert settings dicts to classes for ease
constrain_settings = Dict2Class(constrain_settings_dict)
forcing_settings = Dict2Class(forcing_settings_dict)
actuation_settings = Dict2Class(actuation_settings_dict)
self_contact_settings = Dict2Class(self_contact_settings_dict)
fiber_connection_settings = Dict2Class(fiber_connection_settings_dict)

# test_muscle = Samuel_supercoil_stl(experimental_data=True,muscle_length=10e-3)
# test_muscle = Samuel_monocoil(coil_radius_modifier=0.95,fiber_radius_modifier=1.05,experimental_data=True)
# test_muscle = Samuel_supercoil_stl_single_fiber()
# test_muscle = Liuyang_monocoil(experimental_data=True)
# test_muscle = Samuel_monocoil_paper(coil_radius_modifier=1.03,fiber_radius_modifier=0.97,muscle_length=10e-3,experimental_data=True)
# test_muscle = Samuel_supercoil_paper(experimental_data=True,muscle_length=10e-3)
# test_muscle = robot_supercoil_paper(experimental_data=False,muscle_length=10)
test_muscle = Samuel_monocoil_paper(coil_radius_modifier=1.03,fiber_radius_modifier=0.97,muscle_length=10e-3,experimental_data=False)

old_coil_radius_profile = test_muscle.geometry.radial_profile_list[0]
old_fiber_radius = test_muscle.geometry.fiber_radius
old_n_elem_per_coil = test_muscle.sim_settings.n_elem_per_coil
old_nu = test_muscle.sim_settings.nu
def coil_radius_fiber_radius_grid(geometry,material_properties,sim_settings,i,j,width,height):
    coil_radius_range = np.linspace(0.75,1.25,width)
    fiber_radius_range = np.linspace(0.75,1.25,height)
    def new_coil_radius_profile(s):
        return coil_radius_range[i]*old_coil_radius_profile(s)
    geometry.radial_profile_list[0] = new_coil_radius_profile
    sim_settings.n_elem_per_coil = int(old_n_elem_per_coil*max(coil_radius_range[i],1)*max(1/fiber_radius_range[i],1))
    # sim_settings.nu = max(1/fiber_radius_range[i],1)*old_nu
    geometry.fiber_radius = fiber_radius_range[j]*old_fiber_radius
    geometry.start_position = np.array([i*geometry.muscle_length/2,j*geometry.muscle_length/2,0])
    return geometry,material_properties,sim_settings

grid_settings_dict = {
    "width": 25,
    "height": 25,
    "property_function": coil_radius_fiber_radius_grid,
}
grid_settings = Dict2Class(grid_settings_dict)

sim_settings_dict = {
    "sim_name": "PassiveForceTest",
    "final_time": 20,  # seconds
    "rendering_fps": 20,
    "LaplaceFilter": False,
    "LaplaceFilterOrder": 7,
    "plot_video": True,
    "save_data": False,
    "return_data": True,
    "povray_viz": True,
    "additional_curves": False,
    "additional_identifier": "test_2by2",
    "save_folder": "",  # do not change
}
sim_settings = Dict2Class(sim_settings_dict)


n_muscles = 1
for i in range(len(test_muscle.geometry.n_ply_per_coil_level)):
    n_muscles *= test_muscle.geometry.n_ply_per_coil_level[i]


tested_idx = [-1]
# tested_idx = [0, -6]

# tested_idx = range(len(test_muscle.passive_force_experimental))
# tested_idx = range(len(test_muscle.passive_force_experimental)-5)
additional_curve_list = []

# additional_curve_list = [(test_muscle.passive_list, "Passive Force", "k")]
# additional_curve_list = [(test_muscle.no_gap_passive,"experiments","k")]


if len(additional_curve_list) > 0 and sim_settings.additional_curves == False:
    raise Exception(
        "You have additional curves to plot but you have set the plotting option to false"
    )
elif len(additional_curve_list) == 0 and sim_settings.additional_curves == True:
    raise Exception(
        "You have no additional curves to plot but you have set the plotting option to True"
    )

current_path = os.getcwd()
sim_settings.save_folder = os.path.join(
    current_path, sim_settings.sim_name + "/" + test_muscle.name + "/data"
)


if constrain_settings.isometric_test and not constrain_settings.isobaric_test:
    passive_force_sim = np.zeros_like(test_muscle.passive_strain_experimental)
    for i in tested_idx:
        forcing_settings.desired_muscle_strain = (
            test_muscle.passive_strain_experimental[i]
        )
        print("Current Strain:" + str(forcing_settings.desired_muscle_strain))
        data = grid_muscle_stretching_actuation_simulator(
            input_muscle=test_muscle,  # the type of muscle used
            constrain_settings=constrain_settings,  # how the muscle is constrained
            forcing_settings=forcing_settings,  # what external forcing it is experiencing
            actuation_settings=actuation_settings,  # how is it actuated
            self_contact_settings=self_contact_settings,  # self contact settings
            fiber_connection_settings=fiber_connection_settings,  # fiber-fiber interaction settings
            sim_settings=sim_settings,
            grid_settings=grid_settings,
        )


elif not constrain_settings.isometric_test and constrain_settings.isobaric_test:
    base_area = np.pi * (test_muscle.geometry.fiber_radius ** 2)
    strain_sim = np.zeros_like(test_muscle.passive_force_experimental)
    coil_radius_sim = np.zeros_like(test_muscle.passive_force_experimental)
    initial_coil_radius = 0
    for i in tested_idx:
        forcing_settings.force_mag = test_muscle.passive_force_experimental[i] / (
            n_muscles
            * test_muscle.sim_settings.E_scale
        )
        print(
            "Current Force:",
            test_muscle.passive_force_experimental[i],
            "Current Normalized Force Mag:",
            forcing_settings.force_mag,
        )
        data = grid_muscle_stretching_actuation_simulator(
            input_muscle=test_muscle,  # the type of muscle used
            constrain_settings=constrain_settings,  # how the muscle is constrained
            forcing_settings=forcing_settings,  # what external forcing it is experiencing
            actuation_settings=actuation_settings,  # how is it actuated
            self_contact_settings=self_contact_settings,  # self contact settings
            fiber_connection_settings=fiber_connection_settings,  # fiber-fiber interaction settings
            sim_settings=sim_settings,
            grid_settings=grid_settings,
        )

