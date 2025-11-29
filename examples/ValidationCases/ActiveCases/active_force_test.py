import numpy as np
import os
from elastica import *
from coiled_muscle_modeling import *
import matplotlib

matplotlib.use("TkAgg")
from matplotlib import pyplot as plt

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


# test_muscle = Samuel_supercoil_stl(experimental_data=True,muscle_length=10e-3)
# test_muscle = Samuel_monocoil(coil_radius_modifier=0.95,fiber_radius_modifier=1.05,experimental_data=True)
# test_muscle = Samuel_supercoil_stl_single_fiber()
# test_muscle = Liuyang_monocoil(experimental_data=True)
# test_muscle = Samuel_monocoil_paper(coil_radius_modifier=1.03,fiber_radius_modifier=0.97,muscle_length=10e-3,experimental_data=True)
# test_muscle = Samuel_supercoil_paper(experimental_data=True,muscle_length=10e-3)
# test_muscle = robot_supercoil_paper(experimental_data=False,muscle_length=10)
# test_muscle = SamuelPaperMonocoil(
#                             coil_radius_modifier=1.03,
#                             fiber_radius_modifier=0.97,
#                             muscle_length=Measured(10,MuscleUnits.mm()),
#                             unit_collection=SI())
# test_muscle = SamuelPaperSupercoil(muscle_length=Measured(10,MuscleUnits.mm()),unit_collection=SI())
test_muscle = SamuelPaperMonocoil(
                            coil_radius_modifier=1.0,
                            fiber_radius_modifier=1.0,
                            muscle_length=Measured(10,MuscleUnits.mm()),
                            unit_collection=SI())


sim_settings = SingleMuscleSimSettings(
                sim_name="ActiveForceTest",
                additional_identifier="",
                final_time=10,
                constrain_settings=SingleMuscleSimSettings.ConstrainSettings(
                    test_type="Isobaric",
                    constrain_start_time=0.0,
                ),
                forcing_settings=SingleMuscleSimSettings.ForcingSettings(
                    force_magnitude= 25.0,
                    desired_muscle_strain= 1.0,
                    start_force_direction= np.array([0.0, 0.0, -1.0]),
                    end_force_direction= np.array([0.0, 0.0, 1.0]),
                    ramp_up_duration= 1.0,
                    forcing_start_time= 0.0,
                ),
                actuation_settings=SingleMuscleSimSettings.ActuationSettings(
                    actuate=True,
                    actuation_duration=0.1,
                ),
                post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
                    save_folder = os.getcwd(),
                )
                )

tested_idx = [9,19]


current_path = os.getcwd()
sim_settings.save_folder = os.path.join(
    current_path, sim_settings.sim_name + "/" + test_muscle.name + "/data"
)


if sim_settings.constrain_settings.test_type=="Isometric":
    active_force_sim = np.zeros_like(test_muscle.active_strain_experimental)
    for i in tested_idx:
        sim_settings.forcing_settings.desired_muscle_strain = (
            test_muscle.active_strain_experimental[i]
        )
        print("Current Strain:" + str(sim_settings.forcing_settings.desired_muscle_strain))
        analysis_dict_list,rendering_dict_list = muscle_stretching_actuation_simulator(
            input_muscle_base=test_muscle,
            sim_settings=sim_settings,
        )

        time = analysis_dict_list[0]["time"]

        active_force_measurement_time = -1  # end of simulation

        internal_force = np.zeros_like(np.array(analysis_dict_list[0]["internal_force"]))
        for muscle_rods in analysis_dict_list:
            internal_force += np.array(muscle_rods["internal_force"])

        active_force_sim[i] = (internal_force[active_force_measurement_time, 2, 0]* test_muscle.sim_settings.E_scale)
        print("Current active Force: " + str(active_force_sim[i]))
    
    simulation_curve = MuscleCurve(
                        Measured(test_muscle.active_strain_experimental[tested_idx],MuscleUnits.strain_units()),
                        Measured(active_force_sim[tested_idx],SI.N()),
                        test_muscle.geometry.cross_sectional_area,
                        "Simulation",
                        "active")

    plt.rc("font", size=8)  # controls default text sizes
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(),y_unit=MuscleUnits.MPa())
    figure.plotCurve(simulation_curve)
    plt.xlim([0, 1.1 * test_muscle.active_strain_experimental[tested_idx[-1]]])

elif sim_settings.constrain_settings.test_type=="Isobaric":
    base_area = np.pi * (test_muscle.geometry.fiber_radius ** 2)
    strain_sim = np.zeros_like(test_muscle.active_force_experimental)
    coil_radius_sim = np.zeros_like(test_muscle.active_force_experimental)
    initial_coil_radius = 0
    # sim_settings.final_time = 5
    for i in tested_idx:
        sim_settings.forcing_settings.force_magnitude = test_muscle.active_force_experimental[i] / (
            test_muscle.geometry.n_rods
            * test_muscle.sim_settings.E_scale
        )
        print(
            "Current Force:",
            test_muscle.active_force_experimental[i],
            "Current Normalized Force Mag:",
            sim_settings.forcing_settings.force_magnitude,
        )
        analysis_dict_list,rendering_dict_list = muscle_stretching_actuation_simulator(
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
                Measured(strain_sim[tested_idx]+test_muscle.post_passive_strain,MuscleUnits.strain_units()),
                Measured(test_muscle.active_force_experimental[tested_idx],SI.N()),
                test_muscle.geometry.cross_sectional_area,
                "Simulation",
                "Active")

    plt.rc("font", size=8)  # controls default text sizes
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(),y_unit=MuscleUnits.MPa())
    figure.plotCurve(simulation_curve,marker = 'o')
    simulation_curve.save_to("simulation_curve",sim_settings.save_folder+ "/")
    print("Slope:{0}".format((test_muscle.active_force_experimental[tested_idx[-1]]-test_muscle.active_force_experimental[tested_idx[0]])/(strain_sim[tested_idx[-1]]-strain_sim[tested_idx[0]])))
else:
    print("Please make sure one of isometric_test or isobaric_test is True, not both")

# figure.plotCurve(test_muscle.experimental_active_curve())
plt.savefig(
    sim_settings.save_folder + "/plot_" + sim_settings.additional_identifier + ".png",
    dpi=300,
)
# plt.show()
# plt.savefig(
#     sim_settings.save_folder + "/plot_" + sim_settings.additional_identifier + ".eps",
#     dpi=300,
# )

# if sim_settings.post_processing_settings.save_data:
#     data_filename = (
#                     sim_settings.sim_name
#                     + "_"
#                     + test_muscle.name
#                     + "_"
#                     + sim_settings.additional_identifier
#                 )
#     simulation_curve.save_to(data_filename,sim_settings.post_processing_settings.save_folder+"/")