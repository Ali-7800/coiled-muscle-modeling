__doc__ = """ Module containing joint classes to connect muscles and mesh rigid bodies together. """
__all__ = ["MuscleMeshRigidBodyFreeJoint"]

from elastica.typing import SystemType
from elastica import FreeJoint
import numpy as np
from numba import njit


@njit(cache=True)
def skew_symmetrize_1D(vec):
    return np.array(
        [[0.0, -vec[2], vec[1]], [vec[2], 0.0, -vec[0]], [-vec[1], vec[0], 0.0]]
    )


class MuscleMeshRigidBodyFreeJoint(FreeJoint):
    """
    This class creates a free joint between a rod and a mesh rigid body at a point offset from
    the center of mass of the rigid body. This joints constrains the relative movement between
    one rod node and a point fixed with respect to the rigid body's frame of reference by applying
    restoring forces.


    Attributes
    ----------
    k: float
        Stiffness coefficient of the joint.
    nu: float
        Damping coefficient of the joint.
    distance_to_point_from_center : float
        distance from joint point to rigid body center.
    direction_to_point_from_center : numpy array (3,)
        direction of joint point with respect to rigid body center.

    """

    def __init__(
        self,
        k,
        nu,
        distance_to_point_from_center,
        direction_to_point_from_center,
        E_scale,
    ):
        """

        Parameters
        ----------
        k: float
           Stiffness coefficient of the joint.
        nu: float
           Damping coefficient of the joint.
        distance_to_point_from_center : float
            distance of joint point to rigid body center.
        direction_to_point_from_center : numpy array (3,)
            direction of joint point with respect to rigid body center.


        """
        self.k = np.array(k)
        self.nu = np.array(nu)
        self.distance_to_point_from_center = distance_to_point_from_center
        self.direction_to_point_from_center = direction_to_point_from_center
        self.E_scale = np.array(E_scale)
        try:
            self.block_size = len(self.k)
        except TypeError:
            self.block_size = 1
            self.distance_to_point_from_center = np.array(
                [self.distance_to_point_from_center]
            )
            self.direction_to_point_from_center = np.array(
                [self.direction_to_point_from_center]
            )
            self.k = np.array([self.k])
            self.nu = np.array([self.nu])
            self.E_scale = np.array([self.E_scale])

    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two, time
    ):
        """
        Apply joint force to the connected rod objects.

        Parameters
        ----------
        system_one : object
            Rod
        index_one : int
            Index of first rod for joint.
        system_two : object
            Mesh rigid-body object

        Returns
        -------

        """
        # try:
        #     iter(index_one)
        # except TypeError:
        index_one = np.array([index_one])
        index_two = np.array([index_two])

        # system_two_omega_collection_skew = _skew_symmetrize(
        #             system_two.omega_collection
        #         )
        system_two_omega_collection_skew = skew_symmetrize_1D(
            system_two.omega_collection[..., 0]
        )

        self.rod_rigid_body_spring_damper(
            system_one.position_collection,
            system_two.position_collection,
            system_one.velocity_collection,
            system_two.velocity_collection,
            system_two.director_collection,
            system_two_omega_collection_skew,
            system_one.external_forces,
            system_two.external_forces,
            system_two.external_torques,
            self.distance_to_point_from_center,
            self.direction_to_point_from_center,
            index_one,
            index_two,
            self.k,
            self.nu,
            self.E_scale,
        )

        return

    @staticmethod
    @njit(cache=True)
    def rod_rigid_body_spring_damper(
        system_one_position_collection,
        system_two_position_collection,
        system_one_velocity_collection,
        system_two_velocity_collection,
        system_two_director_collection,
        system_two_omega_collection_skew,
        system_one_external_forces,
        system_two_external_forces,
        system_two_external_torques,
        distance_to_point_from_center,
        direction_to_point_from_center,
        index_one,
        index_two,
        k,
        nu,
        E_scale,
    ):
        for c in range(len(index_two)):
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            Qd = np.zeros((3,))
            for a in range(3):
                current_point_position[a] += system_two_position_collection[
                    a, index_two[c]
                ]  # com
                current_point_velocity[a] += system_two_velocity_collection[
                    a, index_two[c]
                ]  # com
                for b in range(3):
                    current_point_position[a] += (
                        distance_to_point_from_center[c]
                        * system_two_director_collection[a, b, index_two[c]]
                        * ((direction_to_point_from_center[c])[b])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity[a] += (
                        distance_to_point_from_center[c]
                        * system_two_omega_collection_skew[a, b]
                        * ((direction_to_point_from_center[c])[b])
                    )  # vp = vcom + d(wxN)
                    Qd[a] += (
                        system_two_director_collection[a, b, index_two[c]]
                        * direction_to_point_from_center[c, b]
                    )

            end_distance_vector = (
                current_point_position
                - system_one_position_collection[..., index_one[c]]
            )
            elastic_force = k[c] * end_distance_vector

            relative_velocity = (
                current_point_velocity
                - system_one_velocity_collection[..., index_one[c]]
            )
            damping_force = nu[c] * relative_velocity

            total_force = elastic_force + damping_force
            system_one_external_forces[..., index_one[c]] += total_force/E_scale[k]
            system_two_external_forces[..., index_two[c]] -= total_force
            system_two_external_torques[
                ..., index_two[c]
            ] += distance_to_point_from_center[c] * np.cross(
                Qd,
                total_force,
            )  # rxF


