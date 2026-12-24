"""Steps shared by the simulators."""

import numpy as np
from elastica import (
    AnalyticalLinearDamper,
    BaseSystemCollection,
    CallBacks,
    Constraints,
    Damping,
    Forcing,
    GeneralConstraint,
    LaplaceDissipationFilter,
)

from coiled_muscle_modeling.muscle import (
    ArtficialMuscleActuation,
    CoiledMuscle,
    MemoryBlockConnections,
)


class MuscleCase(
    BaseSystemCollection,
    Constraints,
    MemoryBlockConnections,
    Forcing,
    CallBacks,
    Damping,
):
    pass


def compute_time_steps(muscle_bases, final_time, rendering_fps):
    """
    Returns the time step, the number of steps, and the number of steps between
    two saved frames. The time step is the one that the finest muscle needs.
    """
    dt = np.inf
    for muscle_base in muscle_bases:
        geometry = muscle_base.geometry
        n_turns = geometry.turns_per_length_list[0] * geometry.muscle_length
        n_elem = int(muscle_base.sim_settings.n_elem_per_coil * n_turns)
        dt = min(dt, 0.3 * geometry.muscle_length / n_elem)
    total_steps = int(final_time / dt)
    step_skip = max(1, int(total_steps / (rendering_fps * final_time)))
    return dt, total_steps, step_skip


def add_muscle(simulation, muscle_base, dt):
    """
    Creates a coiled muscle in the simulation, with its damping and the
    interactions between its fibers.
    """
    muscle = CoiledMuscle(muscle_base)
    muscle.append_muscle_to_sim(simulation)

    # connects rods if there is more than one
    muscle.connect_muscle_rods(simulation)
    # prevents penetration
    muscle.apply_self_contact(simulation)

    muscle.dampen_muscle(
        simulation,
        AnalyticalLinearDamper,
        damping_constant=muscle_base.damping.nu,
        time_step=dt,
    )
    if muscle_base.damping.laplace_filter:
        muscle.dampen_muscle(
            simulation,
            LaplaceDissipationFilter,
            filter_order=muscle_base.damping.laplace_filter_order,
        )
    return muscle


def constrain_muscle_end(simulation, muscle, index, translation, rotation=False):
    """
    Constrains the node and the element at `index`, 0 or -1.
    `translation` has one flag for each axis, and `rotation` is for all three.
    """
    muscle.constrain_muscle(
        simulation,
        GeneralConstraint,
        constrained_position_idx=(index,),
        constrained_director_idx=(index,),
        translational_constraint_selector=np.array(translation),
        rotational_constraint_selector=np.array([rotation] * 3),
    )


def actuate_muscle(simulation, muscle, muscle_base, actuation_settings):
    """Heats the muscle, if the settings ask for it."""
    if not actuation_settings.actuate:
        return
    muscle.actuate(
        simulation,
        ArtficialMuscleActuation,
        actuation_time=actuation_settings.actuation_duration,
        start_time=actuation_settings.actuation_start_time,
        actuation_coefficient=muscle_base.sim_settings.actuation_coefficient,
        actuation_power=muscle_base.sim_settings.actuation_power,
        start_temperature=muscle_base.sim_settings.actuation_start_temperature,
        end_temperature=muscle_base.sim_settings.actuation_end_temperature,
        thermal_expansion_coefficient=muscle_base.properties.thermal_expansion_coefficient,
    )
