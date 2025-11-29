import numpy as np
import os
from elastica import *
from coiled_muscle_modeling import *
from matplotlib import pyplot as plt
from elastica._linalg import (
    _batch_product_i_ik_to_k,
    _batch_norm,
)
import matplotlib
matplotlib.use("TkAgg")


test_muscle = SamuelPaperSupercoil(muscle_length=Measured(10,MuscleUnits.mm()),unit_collection=SI())

n_cycles = 4

# what external forcing it is experiencing
def force_mag_func(cycle, given_mag):
    if cycle < n_cycles - 1:
        force_mag = 50 / (test_muscle.geometry.n_rods*test_muscle.sim_settings.E_scale)
    else:
        force_mag = given_mag  # last cycle is the actual test cycle
    return force_mag


def forcing_duration_func(cycle):
    if cycle < n_cycles - 1:
        duration = 10
    else:
        duration = 10  # last cycle is the actual test cycle
    return duration

final_time = forcing_duration_func(n_cycles)
rest_duration = 10
for cycle in range(n_cycles - 1):
    final_time += rest_duration + forcing_duration_func(cycle)

sim_settings = SingleMuscleMulticycleSimSettings(
                sim_name="PassiveForceTestMultiCycle",
                additional_identifier="{0}_cycle".format(n_cycles),
                final_time=final_time,
                constrain_settings=SingleMuscleSimSettings.ConstrainSettings(
                    test_type="Isobaric",
                    constrain_start_time=0.0,
                ),
                forcing_settings=SingleMuscleMulticycleSimSettings.ForcingSettings(
                    force_magnitude= 50,
                    desired_muscle_strain= 1.0,
                    start_force_direction= np.array([0.0, 0.0, -1.0]),
                    end_force_direction= np.array([0.0, 0.0, 1.0]),
                    ramp_up_duration= 1.0,
                    n_cycles=n_cycles,
                    rest_duration=rest_duration,
                    force_mag_func=force_mag_func,
                    forcing_duration_func=forcing_duration_func,
                    forcing_start_time=0.0,
                ),
                actuation_settings=SingleMuscleSimSettings.ActuationSettings(
                    actuate=False,
                    actuation_duration=0,
                ),
                post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
                    save_folder = os.getcwd(),
                )
                )

tested_idx = [1,6,12,19]


current_path = os.getcwd()
sim_settings.save_folder = os.path.join(
    current_path, sim_settings.sim_name + "/" + test_muscle.name + "/data"
)


if sim_settings.constrain_settings.test_type=="Isometric":
    passive_force_sim = np.zeros_like(test_muscle.passive_strain_experimental)
    for i in tested_idx:
        sim_settings.forcing_settings.desired_muscle_strain = (
            test_muscle.passive_strain_experimental[i]
        )
        print("Current Strain:" + str(sim_settings.forcing_settings.desired_muscle_strain))
        analysis_dict_list,rendering_dict_list = muscle_stretching_actuation_simulator_multicycle(
            input_muscle_base=test_muscle,
            sim_settings=sim_settings,
        )

        time = analysis_dict_list[0]["time"]

        passive_force_measurement_time = -1  # end of simulation

        internal_force = np.zeros_like(np.array(analysis_dict_list[0]["internal_force"]))
        for muscle_rods in analysis_dict_list:
            internal_force += np.array(muscle_rods["internal_force"])

        passive_force_sim[i] = (internal_force[passive_force_measurement_time, 2, 0]* test_muscle.sim_settings.E_scale)
        print("Current Passive Force: " + str(passive_force_sim[i]))
    
    simulation_curve = MuscleCurve(
                        Measured(test_muscle.passive_strain_experimental[tested_idx],MuscleUnits.strain_units()),
                        Measured(passive_force_sim[tested_idx],SI.N()),
                        test_muscle.geometry.cross_sectional_area,
                        "Simulation",
                        "Passive")

    plt.rc("font", size=8)  # controls default text sizes
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(),y_unit=MuscleUnits.MPa())
    figure.plotCurve(simulation_curve)
    plt.xlim([0, 1.1 * test_muscle.passive_strain_experimental[tested_idx[-1]]])

elif sim_settings.constrain_settings.test_type=="Isobaric":
    base_area = np.pi * (test_muscle.geometry.fiber_radius ** 2)
    strain_sim = np.zeros_like(test_muscle.passive_force_experimental)
    coil_radius_sim = np.zeros_like(test_muscle.passive_force_experimental)
    initial_coil_radius = 0
    # sim_settings.final_time = 5
    for i in tested_idx:
        sim_settings.forcing_settings.force_magnitude = test_muscle.passive_force_experimental[i] / (
            test_muscle.geometry.n_rods
            * test_muscle.sim_settings.E_scale
        )
        print(
            "Current Force:",
            test_muscle.passive_force_experimental[i],
            "Current Normalized Force Mag:",
            sim_settings.forcing_settings.force_magnitude,
        )
        analysis_dict_list,rendering_dict_list = muscle_stretching_actuation_simulator_multicycle(
            input_muscle_base=test_muscle,
            sim_settings=sim_settings,
        )

        time = analysis_dict_list[0]["time"]

        centerline_position = np.zeros_like(np.array(analysis_dict_list[0]["position"]))
        for muscle_rods in analysis_dict_list:
            centerline_position += np.array(muscle_rods["position"]) / test_muscle.geometry.n_rods

        n = centerline_position.shape[-1]
        strain_sim[i] = np.dot(
            test_muscle.geometry.direction,
            (
                (centerline_position[-1, :, -1] - centerline_position[-1, :, 0])
                - (centerline_position[0, :, -1] - centerline_position[0, :, 0])
            )
            / (centerline_position[0, :, -1] - centerline_position[0, :, 0]),
        )
        coil_radius_sim[i] = np.mean(
            _batch_norm(
                centerline_position[-1, :, :]
                - _batch_product_i_ik_to_k(
                    test_muscle.geometry.direction, centerline_position[-1, :, :]
                ).reshape(1, n)
                * test_muscle.geometry.direction.reshape(3, 1)
            )
        )

        print("Current Strain: " + str(strain_sim[i]))

    simulation_curve = MuscleCurve(
                Measured(strain_sim[tested_idx],MuscleUnits.strain_units()),
                Measured(test_muscle.passive_force_experimental[tested_idx],SI.N()),
                test_muscle.geometry.cross_sectional_area,
                "Simulation",
                "Passive")

    plt.rc("font", size=8)  # controls default text sizes
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(),y_unit=MuscleUnits.MPa())
    figure.plotCurve(simulation_curve,marker = 'o')
    simulation_curve.save_to("simulation_curve",sim_settings.save_folder+ "/")

else:
    print("Please make sure one of isometric_test or isobaric_test is True, not both")

figure.plotCurve(test_muscle.experimental_passive_curve())
plt.savefig(
    sim_settings.save_folder + "/plot_" + sim_settings.additional_identifier + ".png",
    dpi=300,
)
plt.show()
# plt.savefig(
#     sim_settings.save_folder + "/plot_" + sim_settings.additional_identifier + ".eps",
#     dpi=300,
# )

if sim_settings.post_processing_settings.save_data:
    data_filename = (
                    sim_settings.sim_name
                    + "_"
                    + test_muscle.name
                    + "_"
                    + sim_settings.additional_identifier
                )
    simulation_curve.save_to(data_filename,sim_settings.post_processing_settings.save_folder+"/")
