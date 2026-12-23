import os
from typing import Callable

from elastica import PositionVerlet, integrate

from coiled_muscle_modeling.muscle import HierarchicalMuscleBase
from coiled_muscle_modeling.post_processing import (
    build_muscle_scene,
    save_muscle_scene,
)
from coiled_muscle_modeling.simulators.common import MuscleCase, compute_time_steps
from coiled_muscle_modeling.simulators.single_muscle_simulator import (
    SingleMuscleSimSettings,
    add_constant_forces,
    add_test_muscle,
)


def grid_muscle_stretching_actuation_simulator(
    make_muscle: Callable[[int, int], HierarchicalMuscleBase],
    width: int,
    height: int,
    sim_settings: SingleMuscleSimSettings,
):
    """
    Runs the same test on a grid of different muscles, in one simulation.

    Parameters
    ----------
    make_muscle : callable
        make_muscle(i, j) returns a new muscle for column i and row j. Its start
        position places it in the scene. The muscles do not touch each other.
    width, height : int
        Size of the grid.
    sim_settings : SingleMuscleSimSettings

    Returns
    -------
    dict
        For each (i, j), the analysis and the rendering data of the fibers, as
        returned by muscle_stretching_actuation_simulator.
    """
    settings = sim_settings.post_processing_settings
    muscle_bases = {
        (i, j): make_muscle(i, j) for i in range(width) for j in range(height)
    }
    dt, total_steps, step_skip = compute_time_steps(
        muscle_bases.values(), sim_settings.final_time, settings.rendering_fps
    )

    simulation = MuscleCase()
    muscles = []
    data = {}
    for key, muscle_base in muscle_bases.items():
        muscle, analysis_dict_list, rendering_dict_list = add_test_muscle(
            simulation, muscle_base, sim_settings, add_constant_forces, dt, step_skip
        )
        muscles.append(muscle)
        data[key] = (analysis_dict_list, rendering_dict_list)

    simulation.finalize()

    # the initial shape is the rest shape, as after annealing
    for muscle in muscles:
        muscle.fix_shape_and_store_start_properties()

    integrate(PositionVerlet(), simulation, sim_settings.final_time, total_steps)

    if settings.plot_video or settings.povray_viz:
        os.makedirs(sim_settings.save_folder, exist_ok=True)
        rendering_dict_lists = [rendering for _, rendering in data.values()]
        geometry = muscle_bases[(0, 0)].geometry
        scene = build_muscle_scene(
            rendering_dict_lists, geometry.direction, geometry.normal
        )
        save_muscle_scene(
            scene,
            rendering_dict_lists[0][0]["time"],
            sim_settings.save_folder,
            "_".join([sim_settings.sim_name, "grid", str(width), str(height)]),
            interactive=settings.plot_video,
            povray=settings.povray_viz,
        )

    if settings.return_data:
        return data
