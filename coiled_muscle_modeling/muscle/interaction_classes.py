import numpy as np
from numba import njit
from elastica.joint import FreeJoint
from coiled_muscle_modeling.muscle.interaction_blocks import (
    AdhesionBlock,
    DistanceBlock,
    ContactBlock,
    FrictionBlock,
    TorqueBlock,
)

class FreeMuscleConnection(FreeJoint):
    """
    Base class for defining muscle connections, uses interaction blocks to define the connection, this base class applies no connection
    """
    def __init__(
        self,
        distance_block:DistanceBlock,
        adhesion_block:AdhesionBlock,
        contact_block:ContactBlock,
        friction_block:FrictionBlock,
        torque_block:TorqueBlock,
        **kwargs,
    ):
        super().__init__(0, 0)
        self.distance_block = distance_block
        self.adhesion_block = adhesion_block
        self.contact_block = contact_block
        self.friction_block = friction_block
        self.torque_block = torque_block

    def apply_forces(self, system_one, index_one, system_two, index_two, time=0.0):
        pass

class FixedElementParallelConnection(FreeMuscleConnection):
    """
    Class for defining connection between known sets of elements
    """

    def __init__(self,
                distance_block: DistanceBlock,
                adhesion_block: AdhesionBlock,
                contact_block: ContactBlock,
                friction_block: FrictionBlock,
                torque_block: TorqueBlock,
                **kwargs,):
        super().__init__(distance_block, adhesion_block, contact_block, friction_block, torque_block)

    # Apply force is same as free joint
    def apply_forces(self, system_one, index_one, system_two, index_two, time=0.0):
        # TODO: documentation
        rod_one, rod_two = system_one, system_two
        distance, normalized_distance_vector,idx_separate,penetration_strain = self.distance_block.compute_distance(rod_one,rod_two,index_one.flatten(),index_two.flatten())

        spring_force = self.adhesion_block.compute_adhesion(distance,normalized_distance_vector)

        # Compute the total force
        total_force = np.zeros_like(spring_force)
        total_force[:,idx_separate] += spring_force[:,idx_separate] # only apply force when they are separate

        # Compute contact forces. 
        contact_force,idx_penetrate = self.contact_block.compute_contact(rod_one,rod_two,index_one.flatten(),index_two.flatten(),penetration_strain)

        # Add contact forces
        total_force[:,idx_penetrate] += contact_force[:,idx_penetrate]

        # Compute the spring forces in plane. If there is contact spring force is also contributing to contact force
        # so we need to compute it and add to contact_force.
        spring_force_temp_for_contact = np.zeros((3, index_one.flatten().shape[0]))
        spring_force_temp_for_contact[:, idx_penetrate] += spring_force[:, idx_penetrate]
        contact_force += spring_force_temp_for_contact

        # Compute Friction
        friction_force = self.friction_block.compute_friction(rod_one,rod_two,index_one.flatten(),index_two.flatten(),contact_force,normalized_distance_vector)
        total_force += friction_force

        # Re-distribute forces from elements to nodes.
        self.forces_elements_to_nodes(
                                rod_one.external_forces,
                                rod_two.external_forces,
                                index_one.flatten(),
                                index_two.flatten(),
                                total_force)

        torque_on_rod_one_material_frame ,torque_on_rod_two_material_frame  = self.torque_block.compute_torque(
                                                                                                                self.distance_block,
                                                                                                                spring_force,
                                                                                                                rod_one,
                                                                                                                rod_two,
                                                                                                                index_one.flatten(),
                                                                                                                index_two.flatten(),)

        self._apply_torques(
                            torque_on_rod_one_material_frame,
                            torque_on_rod_two_material_frame,
                            index_one.flatten(),
                            index_two.flatten(),
                            rod_one.external_torques,
                            rod_two.external_torques,
                        )

    @staticmethod
    @njit(cache=True)
    def forces_elements_to_nodes(
        rod_one_external_forces,
        rod_two_external_forces,
        index_one,
        index_two,
        total_force):
        block_size = index_one.shape[0]
        for k in range(block_size):
            rod_one_external_forces[0, index_one[k]] += 0.5 * total_force[0, k]
            rod_one_external_forces[1, index_one[k]] += 0.5 * total_force[1, k]
            rod_one_external_forces[2, index_one[k]] += 0.5 * total_force[2, k]

            rod_one_external_forces[0, index_one[k] + 1] += 0.5 * total_force[0, k]
            rod_one_external_forces[1, index_one[k] + 1] += 0.5 * total_force[1, k]
            rod_one_external_forces[2, index_one[k] + 1] += 0.5 * total_force[2, k]

            rod_two_external_forces[0, index_two[k]] -= 0.5 * total_force[0, k]
            rod_two_external_forces[1, index_two[k]] -= 0.5 * total_force[1, k]
            rod_two_external_forces[2, index_two[k]] -= 0.5 * total_force[2, k]

            rod_two_external_forces[0, index_two[k] + 1] -= 0.5 * total_force[0, k]
            rod_two_external_forces[1, index_two[k] + 1] -= 0.5 * total_force[1, k]
            rod_two_external_forces[2, index_two[k] + 1] -= 0.5 * total_force[2, k]


    @staticmethod
    @njit(cache=True)
    def _apply_torques(
        torque_on_rod_one_material_frame,
        torque_on_rod_two_material_frame,
        index_one,
        index_two,
        rod_one_external_torques,
        rod_two_external_torques,
    ):

        blocksize = index_one.shape[0]
        for k in range(blocksize):
            rod_one_external_torques[
                0, index_one[k]
            ] += torque_on_rod_one_material_frame[0, k]
            rod_one_external_torques[
                1, index_one[k]
            ] += torque_on_rod_one_material_frame[1, k]
            rod_one_external_torques[
                2, index_one[k]
            ] += torque_on_rod_one_material_frame[2, k]

            rod_two_external_torques[
                0, index_two[k]
            ] += torque_on_rod_two_material_frame[0, k]
            rod_two_external_torques[
                1, index_two[k]
            ] += torque_on_rod_two_material_frame[1, k]
            rod_two_external_torques[
                2, index_two[k]
            ] += torque_on_rod_two_material_frame[2, k]
