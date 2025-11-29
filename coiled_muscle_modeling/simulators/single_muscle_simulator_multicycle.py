import numpy as np
import os
from elastica import *
from svt import (
    plot_video_without_surface,
    PovraySceneDataFile,
)
from coiled_muscle_modeling import *
from typing import Callable
from coiled_muscle_modeling.simulators.single_muscle_simulator import SingleMuscleSimSettings

class MuscleCase(
    BaseSystemCollection,
    Constraints,
    MemoryBlockConnections,
    Forcing,
    CallBacks,
    Damping,
):
    pass


class SingleMuscleMulticycleSimSettings(SingleMuscleSimSettings):
    def __init__(self, sim_name: str, additional_identifier: str, final_time: float, constrain_settings, forcing_settings, actuation_settings, post_processing_settings) -> None:
        super().__init__(sim_name, additional_identifier, final_time, constrain_settings, forcing_settings, actuation_settings, post_processing_settings)

    class ForcingSettings(SingleMuscleSimSettings.ForcingSettings):
        def __init__(self,
                    force_magnitude:float,
                    desired_muscle_strain:float,
                    start_force_direction:np.ndarray,
                    end_force_direction:np.ndarray,
                    ramp_up_duration:float,
                    n_cycles:int,
                    rest_duration:float,
                    force_mag_func:Callable[[int,float], float],
                    forcing_duration_func:Callable[int, float],
                    forcing_start_time=0.0,
    ) -> None:
            self.force_magnitude = force_magnitude
            self.desired_muscle_strain = desired_muscle_strain
            self.start_force_direction = start_force_direction
            self.end_force_direction = end_force_direction
            Check.condition(ramp_up_duration>0,ValueError,"ramp_up_duration must be greater than 0")
            self.ramp_up_duration = ramp_up_duration
            Check.condition(forcing_start_time>=0,ValueError,"forcing_start_time must be greater than or equal to 0")
            self.forcing_start_time = forcing_start_time
            Check.condition(rest_duration>0,ValueError,"rest_duration must be greater than 0")
            self.rest_duration = rest_duration
            Check.condition(isinstance(n_cycles, int),ValueError,"n_cycles must be an integer")
            self.n_cycles = n_cycles
            self.force_mag_func = force_mag_func
            self.forcing_duration_func = forcing_duration_func

def muscle_stretching_actuation_simulator_multicycle(
    input_muscle_base:HierarchicalMuscleBase,  # the type of muscle used
    sim_settings:SingleMuscleMulticycleSimSettings,
):

    # create new sim
    muscle_sim = MuscleCase()
    # save folder
    os.makedirs(sim_settings.save_folder, exist_ok=True)

    # time step calculation
    n_turns = (input_muscle_base.geometry.turns_per_length_list[0]* input_muscle_base.geometry.muscle_length)
    n_elem = int(input_muscle_base.sim_settings.n_elem_per_coil * n_turns)
    dt = 0.3 * input_muscle_base.geometry.muscle_length / n_elem
    total_steps = int(sim_settings.final_time / dt)
    time_step = np.float64(sim_settings.final_time / total_steps)
    step_skip = int(1.0 / (sim_settings.post_processing_settings.rendering_fps * time_step))

    # create coiled muscle
    muscle = CoiledMuscle(input_muscle_base)

    muscle.append_muscle_to_sim(muscle_sim)

    # connects rods if there is more than one
    muscle.connect_muscle_rods(muscle_sim)

    # Add damping
    muscle.dampen_muscle(
        muscle_sim,
        AnalyticalLinearDamper,
        damping_constant=input_muscle_base.damping.nu,
        time_step=dt,
    )
    if input_muscle_base.damping.laplace_filter:
        muscle.dampen_muscle(
            muscle_sim,
            LaplaceDissipationFilter,
            filter_order=input_muscle_base.damping.laplace_filter_order,
        )

    # Slider constarint
    for i in [0, -1]:
        if i == 0:
            translational_constraint_selector = np.array([True, True, True])
        else:
            translational_constraint_selector = np.array([True, True, False])
        muscle.constrain_muscle(
            muscle_sim,
            GeneralConstraint,
            constrained_position_idx=(i,),
            constrained_director_idx=(i,),
            translational_constraint_selector=translational_constraint_selector,
            rotational_constraint_selector=np.array([False, False, False]),
        )

    # Add self contact to prevent penetration
    muscle.apply_self_contact(muscle_sim)

    # Add endpoint forces to rod
    for cycle in range(sim_settings.forcing_settings.n_cycles):
        force_scale = sim_settings.forcing_settings.force_mag_func(cycle, sim_settings.forcing_settings.force_magnitude)
        end_force = (force_scale * sim_settings.forcing_settings.end_force_direction)  # np.array([0.0, 0.0, 1.0])
        start_force = (force_scale * sim_settings.forcing_settings.start_force_direction)  # np.array([0.0, 0.0, -1.0])
        print(
            "Cycle: " + str(cycle),
            "Force: " + str(end_force * input_muscle_base.sim_settings.E_scale),
        )
        forcing_duration = sim_settings.forcing_settings.forcing_duration_func(cycle)

        cycle_start_time = sim_settings.forcing_settings.forcing_start_time + cycle * (
            sim_settings.forcing_settings.forcing_duration_func(cycle - 1)
            + sim_settings.forcing_settings.rest_duration
        )
        print("Cycle Start Time", cycle_start_time)
        if sim_settings.forcing_settings.desired_muscle_strain > 0:
            muscle.add_forcing_to_muscle(
                muscle_sim,
                EndpointForcesWithStartTime,
                start_force=start_force,
                end_force=end_force,
                ramp_up_time=sim_settings.forcing_settings.ramp_up_duration,
                ramp_down_time=sim_settings.forcing_settings.ramp_up_duration,
                start_time=cycle_start_time,
                end_time=cycle_start_time + forcing_duration,
            )

    # actaute muscle
    if sim_settings.actuation_settings.actuate:
        muscle.actuate(
            muscle_sim,
            ArtficialMuscleActuation,
            contraction_time=sim_settings.actuation_settings.actuation_duration,
            start_time=sim_settings.actuation_settings.start_time,
            kappa_change=input_muscle_base.sim_settings.actuation_kappa_change,
            slope_adjuster=input_muscle_base.sim_settings.actuation_slope_adjuster,
            room_temperature=input_muscle_base.sim_settings.actuation_start_temperature,
            end_temperature=input_muscle_base.sim_settings.actuation_end_temperature,
            youngs_modulus_coefficients=input_muscle_base.properties.youngs_modulus_coefficients,
            thermal_expansion_coefficient=input_muscle_base.properties.thermal_expansion_coefficient,
        )

    if sim_settings.constrain_settings.test_type == "Isometric":
        if sim_settings.forcing_settings.desired_muscle_strain > 0.0:
            muscle.constrain_muscle(
                muscle_sim,
                IsometricStrainBC,
                desired_length=(1 + sim_settings.forcing_settings.desired_muscle_strain)
                * input_muscle_base.geometry.muscle_length,
                constraint_node_idx=[0, -1],
                length_node_idx=[0, -1],
                direction=input_muscle_base.geometry.direction,
            )
        else:
            muscle.constrain_muscle(
                muscle_sim,
                IsometricBC,
                constrain_start_time=sim_settings.constrain_settings.constrain_start_time,
                constrained_nodes=[0, -1],
            )

    analysis_dict_list = []  # list which collected data will be append
    rendering_dict_list = []
    # set the diagnostics for rod and collect data
    muscle.muscle_callback(
        muscle_sim,
        analysis_dict_list,
        rendering_dict_list,
        step_skip,
    )

    # finalize simulation
    muscle_sim.finalize()

    # store initial properties for actuation
    # fix muscle shape/annealing
    muscle.fix_shape_and_store_start_properties()

    # Run the simulation
    time_stepper = PositionVerlet()
    integrate(time_stepper, muscle_sim, sim_settings.final_time, total_steps)

    # plotting the videos
    if sim_settings.post_processing_settings.plot_video:
        if sim_settings.constrain_settings.test_type == "Isometric":
            filename_video = (
                sim_settings.sim_name
                + "_strain_"
                + str(sim_settings.forcing_settings.desired_muscle_strain)
                + "_"
                + input_muscle_base.name
                + "_"
                + sim_settings.additional_identifier
                + ".mp4"
            )
        elif sim_settings.constrain_settings.test_type == "Isobaric":
            filename_video = (
                sim_settings.sim_name
                + "_force_mag_"
                + str(sim_settings.forcing_settings.force_magnitude)
                + "_"
                + input_muscle_base.name
                + "_"
                + sim_settings.additional_identifier
                + ".mp4"
            )
        else:
            filename_video = (
                sim_settings.sim_name
                + "_temperature_"
                + str(input_muscle_base.sim_settings.actuation_end_temperature)
                + "_"
                + input_muscle_base.name
                + "_"
                + sim_settings.additional_identifier
                + ".mp4"
            )

        plot_video_without_surface(
            rendering_dict_list,
            folder_name=sim_settings.save_folder,
            video_name=filename_video,
            fps=sim_settings.post_processing_settings.rendering_fps,
            step=1,
            vis3D=False,
            visXY=False,
            visXZ=True,
            visZY=False,
            x_limits=[
                -input_muscle_base.geometry.muscle_length / 2,
                input_muscle_base.geometry.muscle_length / 2,
            ],
            y_limits=[
                -input_muscle_base.geometry.muscle_length / 2,
                input_muscle_base.geometry.muscle_length / 2,
            ],
            z_limits=[
                -1.1 * input_muscle_base.geometry.muscle_length,
                2.1 * input_muscle_base.geometry.muscle_length,
            ],
        )
    if sim_settings.post_processing_settings.povray_viz or sim_settings.post_processing_settings.rhino_viz:
        if sim_settings.constrain_settings.test_type == "Isometric":
            filename = (
                sim_settings.sim_name
                + "_strain_"
                + str(sim_settings.forcing_settings.desired_muscle_strain)
                + "_"
                + input_muscle_base.name
                + "_"
                + sim_settings.additional_identifier
            )
        elif sim_settings.constrain_settings.test_type == "Isobaric":
            filename = (
                sim_settings.sim_name
                + "_force_mag_"
                + str(sim_settings.forcing_settings.force_magnitude)
                + "_"
                + input_muscle_base.name
                + "_"
                + sim_settings.additional_identifier
            )
            if sim_settings.post_processing_settings.povray_viz:  
                datafile = PovraySceneDataFile(name=filename,times=rendering_dict_list[0]["time"])
                datafile.add_rod_group(input_muscle_base.name,rendering_dict_list)
                datafile.save_to(sim_settings.post_processing_settings.save_folder)

            # if sim_settings.rhino_viz:
            #     datafile = RhinoSceneDataFile(name=filename,time=post_processing_dict_list[0]["time"])
            #     datafile.add_rod_group(input_muscle.name,post_processing_dict_list)
            #     datafile.save_to(sim_settings.save_folder)

    if sim_settings.post_processing_settings.return_data:
        return analysis_dict_list,rendering_dict_list
