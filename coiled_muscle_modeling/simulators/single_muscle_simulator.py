import numpy as np
import os
from elastica import PositionVerlet, integrate
from svt import Check
from coiled_muscle_modeling.muscle import (
    EndpointForcesWithStartTime,
    HierarchicalMuscleBase,
    IsometricBC,
    IsometricStrainBC,
)
from coiled_muscle_modeling.post_processing import (
    MuscleCurve,
    build_muscle_scene,
    save_muscle_scene,
)
from coiled_muscle_modeling.simulators.common import (
    MuscleCase,
    actuate_muscle,
    add_muscle,
    compute_time_steps,
    constrain_muscle_end,
)

class SingleMuscleSimSettings:
    def __init__(
        self,
        sim_name:str,
        additional_identifier:str,
        final_time: float,
        constrain_settings,
        forcing_settings,
        actuation_settings,
        post_processing_settings,
        ) -> None:
        self.sim_name = sim_name
        self.additional_identifier = additional_identifier
        Check.condition(final_time>0,ValueError,"final_time must be greater than 0")
        self.final_time = final_time
        Check.object_class(constrain_settings,SingleMuscleSimSettings.ConstrainSettings,"constrain_settings")
        self.constrain_settings = constrain_settings
        Check.object_class(forcing_settings,SingleMuscleSimSettings.ForcingSettings,"forcing_settings")
        self.forcing_settings = forcing_settings
        Check.object_class(actuation_settings,SingleMuscleSimSettings.ActuationSettings,"actuation_settings")
        self.actuation_settings = actuation_settings
        Check.object_class(post_processing_settings,SingleMuscleSimSettings.PostProcessingSettings,"post_processing_settings")
        self.post_processing_settings = post_processing_settings
        self.save_folder = post_processing_settings.save_folder

    class ConstrainSettings:
        def __init__(self,
                    test_type:str,
                    constrain_start_time=0.0) -> None:
            Check.validity(test_type,"test_type",["Isometric","Isobaric","Actuation"])
            self.test_type = test_type
            Check.condition(constrain_start_time>=0,ValueError,"constrain_start_time must be greater than or equal to 0")
            self.constrain_start_time = constrain_start_time
    
    class ForcingSettings:
        def __init__(self,
                    force_magnitude:float,
                    desired_muscle_strain:float,
                    start_force_direction:np.ndarray,
                    end_force_direction:np.ndarray,
                    ramp_up_duration:float,
                    forcing_start_time=0.0) -> None:
            self.force_magnitude = force_magnitude
            self.desired_muscle_strain = desired_muscle_strain
            self.start_force_direction = start_force_direction
            self.end_force_direction = end_force_direction
            Check.condition(ramp_up_duration>0,ValueError,"ramp_up_duration must be greater than 0")
            self.ramp_up_duration = ramp_up_duration
            Check.condition(forcing_start_time>=0,ValueError,"forcing_start_time must be greater than or equal to 0")
            self.forcing_start_time = forcing_start_time
    
    class ActuationSettings:
        def __init__(
                    self,
                    actuate:bool,
                    actuation_duration:float,
                    actuation_start_time=0.0,
                    ) -> None:
            self.actuate = actuate
            if self.actuate:
                Check.condition(actuation_duration>0,ValueError,"ramp_up_time must be greater than 0")
                self.actuation_duration = actuation_duration
                Check.condition(actuation_start_time>=0,ValueError,"actuation_start_time must be greater than or equal to 0")
                self.actuation_start_time = actuation_start_time
    
    class PostProcessingSettings:
        def __init__(self,
                    rendering_fps= 20,
                    plot_video= True,
                    save_data= True,
                    return_data= True,
                    povray_viz= True,
                    save_folder= "",
                    additional_curves= [],
                    ) -> None:
            self.rendering_fps = rendering_fps
            self.plot_video = plot_video
            self.save_data = save_data
            self.return_data = return_data
            self.povray_viz = povray_viz
            if save_folder  != "":
                self.save_folder = save_folder
            else:
                self.save_folder = os.getcwd()
            Check.list_class(additional_curves,MuscleCurve,"Curve","Additional curves")
            self.additional_curves = additional_curves


def save_rendering(input_muscle_base, sim_settings, rendering_dict_list):
    """Save the renderings that the post processing settings ask for."""
    settings = sim_settings.post_processing_settings
    if not (settings.plot_video or settings.povray_viz):
        return

    test_type = sim_settings.constrain_settings.test_type
    if test_type == "Isometric":
        varied = "strain_" + str(sim_settings.forcing_settings.desired_muscle_strain)
    elif test_type == "Isobaric":
        varied = "force_mag_" + str(sim_settings.forcing_settings.force_magnitude)
    else:
        varied = "temperature_" + str(
            input_muscle_base.sim_settings.actuation_end_temperature
        )

    scene = build_muscle_scene(
        [rendering_dict_list],
        input_muscle_base.geometry.direction,
        input_muscle_base.geometry.normal,
    )
    save_muscle_scene(
        scene,
        rendering_dict_list[0]["time"],
        sim_settings.save_folder,
        "_".join(
            [
                sim_settings.sim_name,
                varied,
                input_muscle_base.name,
                sim_settings.additional_identifier,
            ]
        ),
        interactive=settings.plot_video,
        povray=settings.povray_viz,
    )


def add_test_muscle(simulation, muscle_base, sim_settings, add_forces, dt, step_skip):
    """
    Adds a muscle and the test that the settings describe to the simulation.
    Returns the muscle and its two lists of recorded data.
    """
    geometry = muscle_base.geometry
    strain = sim_settings.forcing_settings.desired_muscle_strain
    muscle = add_muscle(simulation, muscle_base, dt)

    # the first end is held and the second one slides along the muscle
    constrain_muscle_end(simulation, muscle, 0, translation=[True, True, True])
    constrain_muscle_end(simulation, muscle, -1, translation=[True, True, False])

    if strain > 0:
        add_forces(simulation, muscle, muscle_base, sim_settings.forcing_settings)
    actuate_muscle(simulation, muscle, muscle_base, sim_settings.actuation_settings)

    if sim_settings.constrain_settings.test_type == "Isometric":
        if strain > 0:
            muscle.constrain_muscle(
                simulation,
                IsometricStrainBC,
                desired_length=(1 + strain) * geometry.muscle_length,
                constraint_node_idx=[0, -1],
                length_node_idx=[0, -1],
                direction=geometry.direction,
            )
        else:
            muscle.constrain_muscle(
                simulation,
                IsometricBC,
                constrain_start_time=sim_settings.constrain_settings.constrain_start_time,
                constrained_nodes=[0, -1],
            )

    analysis_dict_list = []
    rendering_dict_list = []
    muscle.muscle_callback(
        simulation, analysis_dict_list, rendering_dict_list, step_skip
    )
    return muscle, analysis_dict_list, rendering_dict_list


def add_constant_forces(simulation, muscle, muscle_base, forcing_settings):
    """Pulls the two ends of the muscle with the force in the settings."""
    muscle.add_forcing_to_muscle(
        simulation,
        EndpointForcesWithStartTime,
        start_force=forcing_settings.force_magnitude
        * forcing_settings.start_force_direction,
        end_force=forcing_settings.force_magnitude
        * forcing_settings.end_force_direction,
        ramp_up_time=forcing_settings.ramp_up_duration,
        ramp_down_time=forcing_settings.ramp_up_duration,
        start_time=forcing_settings.forcing_start_time,
    )


def run_single_muscle(muscle_base, sim_settings, add_forces):
    os.makedirs(sim_settings.save_folder, exist_ok=True)
    dt, total_steps, step_skip = compute_time_steps(
        [muscle_base],
        sim_settings.final_time,
        sim_settings.post_processing_settings.rendering_fps,
    )
    simulation = MuscleCase()
    muscle, analysis_dict_list, rendering_dict_list = add_test_muscle(
        simulation, muscle_base, sim_settings, add_forces, dt, step_skip
    )
    simulation.finalize()

    # the initial shape is the rest shape, as after annealing
    muscle.fix_shape_and_store_start_properties()

    integrate(PositionVerlet(), simulation, sim_settings.final_time, total_steps)

    save_rendering(muscle_base, sim_settings, rendering_dict_list)
    if sim_settings.post_processing_settings.return_data:
        return analysis_dict_list, rendering_dict_list


def muscle_stretching_actuation_simulator(
    input_muscle_base: HierarchicalMuscleBase,  # the type of muscle used
    sim_settings: SingleMuscleSimSettings,
):
    """Pulls, holds or heats one muscle, as the settings ask."""
    return run_single_muscle(input_muscle_base, sim_settings, add_constant_forces)
