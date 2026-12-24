__doc__ = """ Module containing joint classes to connect muscles and rigid bodies together. """
__all__ = ["MuscleMeshRigidBodyFreeJoint"]

import numpy as np
from mesh_pyelastica import RodRigidBodyFreeJoint


class MuscleMeshRigidBodyFreeJoint(RodRigidBodyFreeJoint):
    """
    Joins a node of a muscle fiber to a point of a rigid body with a stiff spring.

    The stiffness of the muscle fibers is divided by E_scale, so the forces in the
    simulated fibers are E_scale times smaller than the real ones. The rigid body is
    not scaled: it takes the full joint force, and the fiber takes the force divided
    by E_scale.

    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    vector_to_point_from_CoM : numpy array (3,)
        Vector from the center of mass of the rigid body to the joint, in the body frame.
    E_scale : float
        The E_scale of the simulation settings of the muscle.
    """

    def __init__(self, k, nu, vector_to_point_from_CoM, E_scale):
        super().__init__(k, nu, vector_to_point_from_CoM)
        self.E_scale = E_scale
        self._force_on_rod = np.zeros((3, 1))

    def apply_forces(self, system_one, index_one, system_two, index_two, time=0.0):
        """
        Parameters
        ----------
        system_one : object
            Muscle fiber
        index_one : int
            Index of the connected node of the fiber.
        system_two : object
            Rigid body
        index_two : int
            0, because a rigid body has one node.
        """
        self._force_on_rod[:] = 0.0
        self.rod_rigid_body_spring_damper(
            system_one.position_collection[..., index_one],
            system_two.position_collection[..., index_two],
            system_one.velocity_collection[..., index_one],
            system_two.velocity_collection[..., index_two],
            system_two.director_collection[..., index_two],
            system_two.omega_collection[..., index_two],
            self._force_on_rod,
            system_two.external_forces,
            system_two.external_torques,
            self.vector_to_point_from_CoM,
            self.k,
            self.nu,
            0,
            index_two,
        )
        system_one.external_forces[..., index_one] += (
            self._force_on_rod[..., 0] / self.E_scale
        )
