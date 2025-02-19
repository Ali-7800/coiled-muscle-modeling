__doc__ = """ Module containing joint classes to connect multiple rods together. """

from elastica._linalg import _batch_product_k_ik_to_ik
from elastica._rotations import _inv_rotate, _skew_symmetrize
from elastica.typing import SystemType, RodType
from elastica.joint import FreeJoint
from math import sqrt
import numba
import numpy as np


class MeshRigidBodyRodJoint(FreeJoint):
    def __init__(
        self,
        k,
        nu,
        distance_to_point_from_center,
        direction_to_point_from_center,
        E_scale,
        **kwargs,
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
        self.k = k
        self.nu = nu
        self.distance_to_point_from_center = distance_to_point_from_center
        self.direction_to_point_from_center = direction_to_point_from_center
        self.E_scale = E_scale
        self.block_size = len(direction_to_point_from_center)

    def apply_forces(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two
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

        for k,index_2 in enumerate(index_two):
            current_point_position = np.zeros((3,))
            current_point_velocity = np.zeros((3,))
            system_two_omega_collection_skew = _skew_symmetrize(
                system_two.omega_collection
            )
            for i in range(3):
                current_point_position[i] += system_two.position_collection[i, index_2] #com
                current_point_velocity[i] += system_two.velocity_collection[i, index_2] #com
                for j in range(3):
                    current_point_position[i] += (
                        self.distance_to_point_from_center[k]
                        * system_two.director_collection[i, j, index_2]
                        * ((self.direction_to_point_from_center[k])[j])
                    )  # rp = rcom + dQN (N is direction to p from com)
                    current_point_velocity[i] += (
                        self.distance_to_point_from_center[k]
                        * system_two_omega_collection_skew[i, j, index_2]
                        * ((self.direction_to_point_from_center[k])[j])
                    )  # vp = vcom + d(wxN)

            end_distance_vector = (
                current_point_position
                - system_one.position_collection[..., index_one[k]]
            )
            print(end_distance_vector)
            elastic_force = self.k[k] * end_distance_vector
            # print(np.linalg.norm(elastic_force),np.linalg.norm(end_distance_vector),block)

            relative_velocity = (
                current_point_velocity
                - system_one.velocity_collection[..., index_one[k]]
            )
            damping_force = self.nu[k] * relative_velocity

            total_force = elastic_force + damping_force
            system_one.external_forces[..., index_one[k]] += total_force/self.E_scale[k] #(force on muscle will normalized by E_scale)
            system_two.external_forces[..., index_2] -= total_force #(force on rigid body will not normalized by E_scale)
            system_two.external_torques[..., index_2] += self.distance_to_point_from_center[k] * np.cross(system_two.director_collection[..., index_2]@ self.direction_to_point_from_center[k],total_force,)#rxF

        return

    def apply_torques(
        self, system_one: SystemType, index_one, system_two: SystemType, index_two
    ):
        """
        Apply restoring joint torques to the connected rod objects.

        In FreeJoint class, this routine simply passes.

        Parameters
        ----------
        system_one : object
            Rod or rigid-body object
        index_one : int
            Index of first rod for joint.
        system_two : object
            Rod or rigid-body object
        index_two : int
            Index of second rod for joint.

        Returns
        -------

        """
        pass
