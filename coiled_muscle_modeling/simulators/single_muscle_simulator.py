import numpy as np
import os
from elastica import *
from svt import Check
from coiled_muscle_modeling.muscle import *
from coiled_muscle_modeling.post_processing import *

class MuscleCase(
    BaseSystemCollection,
    Constraints,
    MemoryBlockConnections,
    Forcing,
    CallBacks,
    Damping,
):
    pass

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
        rendering_dict_list,
        input_muscle_base.geometry.muscle_length,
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


def muscle_stretching_actuation_simulator(
    input_muscle_base:HierarchicalMuscleBase,  # the type of muscle used
    sim_settings:SingleMuscleSimSettings,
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

    force_scale = sim_settings.forcing_settings.force_magnitude
    end_force = (
        force_scale * sim_settings.forcing_settings.end_force_direction
    )  # np.array([0.0, 0.0, 1.0])
    start_force = (
        force_scale * sim_settings.forcing_settings.start_force_direction
    )  # np.array([0.0, 0.0, -1.0])
    print("Force: " + str(end_force * input_muscle_base.sim_settings.E_scale))

    # Add endpoint forces to rod
    if sim_settings.forcing_settings.desired_muscle_strain > 0:
        muscle.add_forcing_to_muscle(
            muscle_sim,
            EndpointForcesWithStartTime,
            start_force=start_force,
            end_force=end_force,
            ramp_up_time=sim_settings.forcing_settings.ramp_up_duration,
            ramp_down_time=sim_settings.forcing_settings.ramp_up_duration,
            start_time=sim_settings.forcing_settings.forcing_start_time,
        )

    # actaute muscle
    if sim_settings.actuation_settings.actuate:
        muscle.actuate(
            muscle_sim,
            ArtficialMuscleActuation,
            actuation_time=sim_settings.actuation_settings.actuation_duration,
            start_time=sim_settings.actuation_settings.actuation_start_time,
            actuation_coefficient=input_muscle_base.sim_settings.actuation_coefficient,
            actuation_power=input_muscle_base.sim_settings.actuation_power,
            start_temperature=input_muscle_base.sim_settings.actuation_start_temperature,
            end_temperature=input_muscle_base.sim_settings.actuation_end_temperature,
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

    save_rendering(input_muscle_base, sim_settings, rendering_dict_list)

    if sim_settings.post_processing_settings.return_data:
        return analysis_dict_list,rendering_dict_list
