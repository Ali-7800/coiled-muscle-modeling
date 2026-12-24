import copy

import numpy as np
from elastica import PositionVerlet
from svt import Check
from tqdm import tqdm

from coiled_muscle_modeling.muscle import (
    EndpointForcesWithStartTime,
    HierarchicalMuscleBase,
    IsometricBC,
    IsometricStrainBC,
)
from coiled_muscle_modeling.post_processing import (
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
from coiled_muscle_modeling.simulators.single_muscle_simulator import (
    SingleMuscleSimSettings,
)


class SeriesMuscleSimSettings:
    """
    Settings of a simulation of two muscles joined end to end.

    Parameters
    ----------
    sim_name : str
    final_time : float
    muscle_strain : float
        How far each muscle is stretched before its outer end is fixed.
        With 0, the outer ends are fixed from the start.
    stretching_force : float
        Force on the outer end of each fiber while the muscles are stretched. Like
        the stiffness of the fibers, it is divided by E_scale.
    actuation_settings : SingleMuscleSimSettings.ActuationSettings
        How the first muscle is heated. The second muscle stays passive.
    post_processing_settings : SingleMuscleSimSettings.PostProcessingSettings
    """

    ActuationSettings = SingleMuscleSimSettings.ActuationSettings
    PostProcessingSettings = SingleMuscleSimSettings.PostProcessingSettings

    def __init__(
        self,
        sim_name: str,
        final_time: float,
        muscle_strain: float,
        stretching_force: float,
        actuation_settings,
        post_processing_settings,
    ) -> None:
        Check.condition(final_time > 0, ValueError, "final_time must be greater than 0")
        Check.condition(
            muscle_strain == 0 or (muscle_strain > 0 and stretching_force > 0),
            ValueError,
            "a positive muscle_strain needs a positive stretching_force",
        )
        self.sim_name = sim_name
        self.final_time = final_time
        self.muscle_strain = muscle_strain
        self.stretching_force = stretching_force
        self.actuation_settings = actuation_settings
        self.post_processing_settings = post_processing_settings


def series_muscle_contraction_simulation(
    first_muscle_base: HierarchicalMuscleBase,
    second_muscle_base: HierarchicalMuscleBase,
    sim_settings: SeriesMuscleSimSettings,
):
    """
    Simulates two muscles joined end to end between two fixed points. Heating the
    first one stretches the second one.

    Returns
    -------
    analysis_dict_lists, rendering_dict_lists : list
        For each of the two muscles, the recorded data of its fibers.
    """
    post_processing_settings = sim_settings.post_processing_settings

    first_muscle_base = copy.deepcopy(first_muscle_base)
    second_muscle_base = copy.deepcopy(second_muscle_base)
    muscle_bases = [first_muscle_base, second_muscle_base]
    direction = first_muscle_base.geometry.direction
    second_muscle_base.geometry.start_position = (
        first_muscle_base.geometry.start_position
        + first_muscle_base.geometry.muscle_length * direction
    )

    dt, total_steps, step_skip = compute_time_steps(
        muscle_bases, sim_settings.final_time, post_processing_settings.rendering_fps
    )

    simulation = MuscleCase()
    muscles = [add_muscle(simulation, base, dt) for base in muscle_bases]

    # The end of each muscle is tied to the mean end position of the other one,
    # which is updated at every step.
    first_end = np.zeros(3)
    second_start = np.zeros(3)
    muscles[0].connect_muscle_to_point(simulation, nu=0, point=second_start, index=-1)
    muscles[1].connect_muscle_to_point(simulation, nu=0, point=first_end, index=0)

    analysis_dict_lists = [[], []]
    rendering_dict_lists = [[], []]
    for i, (muscle, outer_index) in enumerate(zip(muscles, [0, -1])):
        # both ends slide along the muscle without turning
        for index in [0, -1]:
            constrain_muscle_end(
                simulation,
                muscle,
                index,
                translation=[True, True, False],
                rotation=True,
            )

        if sim_settings.muscle_strain > 0:
            pull = sim_settings.stretching_force * direction
            muscle.constrain_muscle(
                simulation,
                IsometricStrainBC,
                desired_length=(1 + sim_settings.muscle_strain)
                * muscle_bases[i].geometry.muscle_length,
                constraint_node_idx=[outer_index],
                length_node_idx=[0, -1],
                direction=direction,
            )
            muscle.add_forcing_to_muscle(
                simulation,
                EndpointForcesWithStartTime,
                start_force=-pull if outer_index == 0 else np.zeros(3),
                end_force=pull if outer_index == -1 else np.zeros(3),
                ramp_up_time=dt,
                ramp_down_time=dt,
                start_time=0.0,
            )
        else:
            muscle.constrain_muscle(
                simulation,
                IsometricBC,
                constrain_start_time=0.0,
                constrained_nodes=[outer_index],
            )
        muscle.muscle_callback(
            simulation, analysis_dict_lists[i], rendering_dict_lists[i], step_skip
        )
    actuate_muscle(
        simulation, muscles[0], first_muscle_base, sim_settings.actuation_settings
    )

    simulation.finalize()

    # the initial shape is the rest shape, as after annealing
    for muscle in muscles:
        muscle.fix_shape_and_store_start_properties()

    time_stepper = PositionVerlet()
    time_step = sim_settings.final_time / total_steps
    time = 0.0
    for _ in tqdm(range(total_steps)):
        first_end[:] = end_height(muscles[0], -1, direction)
        second_start[:] = end_height(muscles[1], 0, direction)
        time = time_stepper.step(simulation, time, time_step)

    if post_processing_settings.plot_video or post_processing_settings.povray_viz:
        scene = build_muscle_scene(
            rendering_dict_lists, direction, first_muscle_base.geometry.normal
        )
        save_muscle_scene(
            scene,
            rendering_dict_lists[0][0]["time"],
            post_processing_settings.save_folder,
            "_".join(
                [sim_settings.sim_name, first_muscle_base.name, second_muscle_base.name]
            ),
            interactive=post_processing_settings.plot_video,
            povray=post_processing_settings.povray_viz,
        )

    if post_processing_settings.return_data:
        return analysis_dict_lists, rendering_dict_lists


def end_height(muscle, index, direction):
    """Mean position of the fiber ends, projected on the muscle direction."""
    position = np.mean(
        [rod.position_collection[:, index] for rod in muscle.muscle_rods.values()],
        axis=0,
    )
    return np.dot(position, direction) * direction
