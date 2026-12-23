import copy
from collections import defaultdict

import numpy as np
from elastica import GeneralConstraint, GravityForces, PositionVerlet, integrate
from mesh_pyelastica import (
    DynamicMeshCallBack,
    GeneralRigidBody,
    RigidBodyPointSpring,
)
from svt import Check

from coiled_muscle_modeling.muscle import (
    HierarchicalMuscleBase,
    IsometricBC,
    MuscleMeshRigidBodyFreeJoint,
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


class ParallelMuscleSimSettings:
    """
    Settings of a simulation of two muscles that turn a rigid body.

    Parameters
    ----------
    sim_name : str
    final_time : float
    first_muscle_position, second_muscle_position : numpy.ndarray
        Where the lower ends of the muscles attach to the rigid body at the start,
        in world coordinates.
    pivot_position : numpy.ndarray
        The point that the rigid body turns about, in world coordinates.
    actuation_settings : SingleMuscleSimSettings.ActuationSettings
        How the first muscle is heated. The second muscle stays passive.
    post_processing_settings : SingleMuscleSimSettings.PostProcessingSettings
    gravity : float
        Acceleration that acts on the rigid body, against the muscle direction.
    joint_stiffness, joint_damping : float
        Of the joints between the muscles and the rigid body. The pivot has the
        same stiffness.
    first_muscle_slack : float
        How much longer than the gap that it hangs in the first muscle is, over its
        length. A muscle that was loaded before creeps, and has to take up this
        slack when it is heated before it pulls on the body.
    """

    ActuationSettings = SingleMuscleSimSettings.ActuationSettings
    PostProcessingSettings = SingleMuscleSimSettings.PostProcessingSettings

    def __init__(
        self,
        sim_name: str,
        final_time: float,
        first_muscle_position: np.ndarray,
        second_muscle_position: np.ndarray,
        pivot_position: np.ndarray,
        actuation_settings,
        post_processing_settings,
        gravity=9.81,
        joint_stiffness=1e4,
        joint_damping=1e-2,
        first_muscle_slack=0.0,
    ) -> None:
        Check.condition(final_time > 0, ValueError, "final_time must be greater than 0")
        self.sim_name = sim_name
        self.final_time = final_time
        self.first_muscle_position = first_muscle_position
        self.second_muscle_position = second_muscle_position
        self.pivot_position = pivot_position
        self.actuation_settings = actuation_settings
        self.post_processing_settings = post_processing_settings
        self.gravity = gravity
        self.joint_stiffness = joint_stiffness
        self.joint_damping = joint_damping
        Check.condition(
            0 <= first_muscle_slack < 1,
            ValueError,
            "first_muscle_slack must be between 0 and 1",
        )
        self.first_muscle_slack = first_muscle_slack


def add_rigid_body(simulation, rigid_body, direction, normal, sim_settings, step_skip):
    """
    Adds a rigid body that turns about its pivot, in the plane of the muscles.
    Returns the dictionary that its motion is saved to.
    """
    simulation.append(rigid_body)

    rigid_body_dict = defaultdict(list)
    simulation.collect_diagnostics(rigid_body).using(
        DynamicMeshCallBack, step_skip=step_skip, callback_params=rigid_body_dict
    )

    rotation_axis = np.abs(np.cross(direction, normal))
    Check.condition(
        np.isclose(np.max(rotation_axis), 1.0),
        ValueError,
        "the muscle direction and normal must lie in a coordinate plane",
    )
    simulation.constrain(rigid_body).using(
        GeneralConstraint,
        constrained_position_idx=(0,),
        constrained_director_idx=(0,),
        translational_constraint_selector=np.array([False, False, False]),
        rotational_constraint_selector=rotation_axis < 0.5,
    )
    simulation.add_forcing_to(rigid_body).using(
        RigidBodyPointSpring,
        k=sim_settings.joint_stiffness,
        nu=sim_settings.joint_damping,
        vector_to_point_from_CoM=to_body_frame(rigid_body, sim_settings.pivot_position),
        point_position=sim_settings.pivot_position,
    )
    simulation.add_forcing_to(rigid_body).using(
        GravityForces, acc_gravity=-sim_settings.gravity * direction
    )
    return rigid_body_dict


def to_body_frame(rigid_body, position):
    """Vector from the center of mass to a point in world coordinates."""
    return rigid_body.director_collection[..., 0] @ (
        position - rigid_body.position_collection[..., 0]
    )


def parallel_muscle_contraction_simulation(
    first_muscle_base: HierarchicalMuscleBase,
    second_muscle_base: HierarchicalMuscleBase,
    rigid_body: GeneralRigidBody,
    sim_settings: ParallelMuscleSimSettings,
):
    """
    Simulates two muscles that hang from fixed points and pull on a rigid body, on
    the two sides of its pivot. Heating the first one turns the body, which
    stretches the second one.

    Returns
    -------
    analysis_dict_lists, rendering_dict_lists : list
        For each of the two muscles, the recorded data of its fibers.
    rigid_body_dict : dict
        The recorded motion of the rigid body.
    """
    post_processing_settings = sim_settings.post_processing_settings

    # the start positions depend on the body, and the caller's muscles are kept
    muscle_bases = [copy.deepcopy(first_muscle_base), copy.deepcopy(second_muscle_base)]
    positions = [
        sim_settings.first_muscle_position,
        sim_settings.second_muscle_position,
    ]
    direction = first_muscle_base.geometry.direction
    normal = first_muscle_base.geometry.normal

    dt, total_steps, step_skip = compute_time_steps(
        muscle_bases, sim_settings.final_time, post_processing_settings.rendering_fps
    )

    simulation = MuscleCase()
    rigid_body_dict = add_rigid_body(
        simulation, rigid_body, direction, normal, sim_settings, step_skip
    )

    muscles = []
    analysis_dict_lists = [[], []]
    rendering_dict_lists = [[], []]
    slacks = [sim_settings.first_muscle_slack, 0.0]
    for i, (muscle_base, position) in enumerate(zip(muscle_bases, positions)):
        # a slack muscle starts lower, and its joint lifts its end to the body
        muscle_base.geometry.start_position = (
            position - slacks[i] * muscle_base.geometry.muscle_length * direction
        )
        muscle = add_muscle(simulation, muscle_base, dt)
        muscles.append(muscle)

        # the upper end is fixed
        constrain_muscle_end(simulation, muscle, -1, translation=[True, True, False])
        muscle.constrain_muscle(
            simulation, IsometricBC, constrain_start_time=0.0, constrained_nodes=[-1]
        )
        # and the lower end is joined to the rigid body
        muscle.connect_to(
            simulation,
            rigid_body,
            MuscleMeshRigidBodyFreeJoint,
            first_connect_idx=0,
            second_connect_idx=0,
            k=sim_settings.joint_stiffness,
            nu=sim_settings.joint_damping,
            vector_to_point_from_CoM=to_body_frame(rigid_body, position),
            E_scale=muscle_base.sim_settings.E_scale,
        )
        muscle.muscle_callback(
            simulation, analysis_dict_lists[i], rendering_dict_lists[i], step_skip
        )
    actuate_muscle(
        simulation, muscles[0], muscle_bases[0], sim_settings.actuation_settings
    )

    simulation.finalize()

    # the initial shape is the rest shape, as after annealing
    for muscle in muscles:
        muscle.fix_shape_and_store_start_properties()

    integrate(PositionVerlet(), simulation, sim_settings.final_time, total_steps)

    if post_processing_settings.plot_video or post_processing_settings.povray_viz:
        scene = build_muscle_scene(
            rendering_dict_lists,
            direction,
            -np.cross(direction, normal),
            rigid_body,
            rigid_body_dict,
        )
        save_muscle_scene(
            scene,
            rigid_body_dict["time"],
            post_processing_settings.save_folder,
            "_".join(
                [sim_settings.sim_name, first_muscle_base.name, second_muscle_base.name]
            ),
            interactive=post_processing_settings.plot_video,
            povray=post_processing_settings.povray_viz,
        )

    if post_processing_settings.return_data:
        return analysis_dict_lists, rendering_dict_lists, rigid_body_dict
