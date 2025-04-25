import numpy as np
from numba import njit
from elastica._linalg import (
    _batch_norm,
    _batch_cross,
    _batch_matvec,
    _batch_dot,
    _batch_matrix_transpose,
)
from svt import Check

"""
Distance Blocks
------------------------------------------------------------------------------------------------------------------------------------------
"""
class DistanceBlock:
    """
    Base class for computing distance between rod for interaction classes, this base class applies computes element center to center distance.
    Any class derived from this base class should have a compute_distance method that returns the distance, and normalized_distance_vector
    """
    def __init__(self,**kwargs) -> None:
        pass

    def compute_distance(self,rod_one,rod_two,index_one,index_two):
        # Compute element positions
        distance, normalized_distance_vector = self.compute_center_to_center_distance(
        rod_one.position_collection,
        rod_two.position_collection,
        index_one,
        index_two)
        return distance,normalized_distance_vector
        
    @staticmethod
    def compute_center_to_center_distance(
        rod_one_position_collection,
        rod_two_position_collection,
        index_one,
        index_two):

        rod_one_element_position = 0.5 * (
            rod_one_position_collection[:, index_one]
            + rod_one_position_collection[:, index_one + 1]
        )
        rod_two_element_position = 0.5 * (
            rod_two_position_collection[:, index_two]
            + rod_two_position_collection[:, index_two + 1]
        )
        distance_vector = rod_two_element_position - rod_one_element_position
        np.round_(distance_vector, 12, distance_vector)
        distance = _batch_norm(distance_vector)
        normalized_distance_vector = np.zeros((distance_vector.shape))
        idx_nonzero_distance = np.where(distance >= 1e-12)[0]
        normalized_distance_vector[..., idx_nonzero_distance] = (
            distance_vector[..., idx_nonzero_distance] / distance[idx_nonzero_distance]
        )
        return distance,normalized_distance_vector

class Surface2SurfaceDistanceBlock(DistanceBlock):
    """
    Class for computing surface to surface distance, takes rod_one and rod_two initialized to get the starting offset and orientation
    """
    def __init__(self,rod_one,rod_two) -> None:
        super().__init__()
        self.offset_btw_rods,self.rod_one_direction_vec_in_material_frame,self.rod_two_direction_vec_in_material_frame = self.get_connection_vector(rod_one,rod_two)

    def compute_distance(self,rod_one,rod_two,index_one,index_two):
        # Compute element positions
        distance,normalized_distance_vector = self.compute_surface_to_surface_distance(
        self.rest_offset_btw_rods,
        index_one,
        index_two,
        rod_one.position_collection,
        rod_two.position_collection,
        self.rod_one_direction_vec_in_material_frame,
        self.rod_two_direction_vec_in_material_frame,
        rod_one.director_collection,
        rod_two.director_collection,
        rod_one.dilatation,
        rod_two.dilatation,
        rod_one.radius,
        rod_two.radius,
        )
        return distance,normalized_distance_vector

    @staticmethod
    def get_connection_vector(rod_one,rod_two):
        # Compute rod element positions
        rod_one_element_position = 0.5 * (
            rod_one.position_collection[..., 1:] + rod_one.position_collection[..., :-1]
        )
        rod_two_element_position = 0.5 * (
            rod_two.position_collection[..., 1:] + rod_two.position_collection[..., :-1]
        )
        # Lets get the distance between rod elements
        distance_vector_rod_one_to_rod_two = (
            rod_two_element_position - rod_one_element_position
        )
        distance_vector_rod_one_to_rod_two_norm = _batch_norm(
            distance_vector_rod_one_to_rod_two
        )

        distance_vector_rod_one_to_rod_two /= distance_vector_rod_one_to_rod_two_norm

        distance_vector_rod_two_to_rod_one = -distance_vector_rod_one_to_rod_two

        rod_one_direction_vec_in_material_frame = _batch_matvec(
            rod_one.director_collection, distance_vector_rod_one_to_rod_two
        )
        rod_two_direction_vec_in_material_frame = _batch_matvec(
            rod_two.director_collection, distance_vector_rod_two_to_rod_one
        )

        offset_btw_rods = distance_vector_rod_one_to_rod_two_norm - (
            rod_one.radius + rod_two.radius
        )
        return offset_btw_rods,rod_one_direction_vec_in_material_frame,rod_two_direction_vec_in_material_frame
    
    @staticmethod
    @njit(cache=True)
    def compute_surface_to_surface_distance(
        rest_offset_btw_rods,
        index_one,
        index_two,
        rod_one_position_collection,
        rod_two_position_collection,
        rod_one_direction_vec_in_material_frame,
        rod_two_direction_vec_in_material_frame,
        rod_one_director_collection,
        rod_two_director_collection,
        rod_one_dilatation,
        rod_two_dilatation,
        rod_one_radius,
        rod_two_radius,
        ):
        rod_one_to_rod_two_connection_vec = _batch_matvec(
            _batch_matrix_transpose(rod_one_director_collection[:, :, index_one]),
            rod_one_direction_vec_in_material_frame,
        )
        rod_two_to_rod_one_connection_vec = _batch_matvec(
            _batch_matrix_transpose(rod_two_director_collection[:, :, index_two]),
            rod_two_direction_vec_in_material_frame,
        )

        # Compute element positions
        rod_one_element_position = 0.5 * (
            rod_one_position_collection[:, index_one]
            + rod_one_position_collection[:, index_one + 1]
        )
        rod_two_element_position = 0.5 * (
            rod_two_position_collection[:, index_two]
            + rod_two_position_collection[:, index_two + 1]
        )

        # If there is an offset between rod one and rod two surface, then it should change as a function of dilatation.
        offset_rod_one = (
            0.5 * rest_offset_btw_rods / np.sqrt(rod_one_dilatation[index_one])
        )
        offset_rod_two = (
            0.5 * rest_offset_btw_rods / np.sqrt(rod_two_dilatation[index_two])
        )

        # Compute vector r*d2 (radius * connection vector) for each rod and element
        rod_one_rd2 = rod_one_to_rod_two_connection_vec * (
            rod_one_radius[index_one] + offset_rod_one
        )
        rod_two_rd2 = rod_two_to_rod_one_connection_vec * (
            rod_two_radius[index_two] + offset_rod_two
        )

        # Compute connection points on the rod surfaces
        surface_position_rod_one = rod_one_element_position + rod_one_rd2
        surface_position_rod_two = rod_two_element_position + rod_two_rd2

        # Compute spring force between two rods
        distance_vector = surface_position_rod_two - surface_position_rod_one
        np.round_(distance_vector, 12, distance_vector)
        distance = _batch_norm(distance_vector)
        normalized_distance_vector = np.zeros((distance_vector.shape))
        idx_nonzero_distance = np.where(distance >= 1e-12)[0]
        normalized_distance_vector[..., idx_nonzero_distance] = (
            distance_vector[..., idx_nonzero_distance] / distance[idx_nonzero_distance]
        )
        return distance,normalized_distance_vector

"""
Adhesion Blocks
------------------------------------------------------------------------------------------------------------------------------------------
"""

class AdhesionBlock:
    """
    Base class for computing adhesion for interaction classes, this base class applies no adhesion
    """
    def __init__(self) -> None:
        pass

    def compute_adhesion(self,distance,normalized_distance_vector):
        return np.zeros_like(normalized_distance_vector)

class LinearAdhesion(AdhesionBlock):
    """
    Class for computing linear adhesion for interaction classes
    """
    def __init__(self,k) -> None:
        super().__init__()
        self.k = k
    
    def compute_adhesion(self,distance,normalized_distance_vector):
        return self.linear_force_curve(distance,normalized_distance_vector,self.k)
    
    @njit(cache=True)
    def linear_force_curve(distance,normalized_distance_vector,k):
        spring_force = (
            k
            * distance
            * normalized_distance_vector
        )
        return spring_force

class TractionSeparationAdhesion(AdhesionBlock):
    """
    Class for computing traction separation adhesion for interaction classes
    """
    def __init__(self,k,decay_factor,separation_distance) -> None:
        super().__init__()
        self.k = k
        self.decay_factor = decay_factor
        self.separation_distance = separation_distance
    
    def compute_adhesion(self,distance,normalized_distance_vector):
        return self.traction_separation_force_curve(distance,normalized_distance_vector,self.k,self.separation_distance,self.decay_factor)
    
    @staticmethod
    @njit(cache=True)
    def traction_separation_force_curve(distance,normalized_distance_vector,k,separation_distance,decay_factor):
        spring_force = (
            k
            * distance
            * normalized_distance_vector
            * (distance <= separation_distance)
        )
        spring_force += (
            k
            * (separation_distance)
            * np.exp(-(distance - separation_distance) / decay_factor)
            * normalized_distance_vector
            * (distance > separation_distance)
        )
        return spring_force

"""
Contact Blocks
------------------------------------------------------------------------------------------------------------------------------------------
"""

class ContactBlock:
    """
    Base class for computing contact for interaction classes, this base class applies hertzian contact
    """
    def __init__(self,k_repulsive) -> None:
        self.k_repulsive = k_repulsive

    def compute_contact(self,rod_one,rod_two,index_one,index_two):
        distance,normalized_distance_vector = DistanceBlock.compute_center_to_center_distance(
            rod_one.position_collection,
            rod_two.position_collection,
            index_one,
            index_two)
        penetration_strain = distance - (rod_one.radius[index_one]+ rod_two.radius[index_two])
        contact_force,idx_penetrate = self.hertzian_contact(self.k_repulsive,penetration_strain,normalized_distance_vector)
        return contact_force,idx_penetrate
    
    @staticmethod
    @njit(cache=True)
    def hertzian_contact(k_repulsive,penetration_strain,normalized_distance_vector):
        idx_penetrate = np.where(penetration_strain <= 0)[0]
        k_contact = np.zeros(penetration_strain.shape[0])
        k_contact_temp = -k_repulsive * np.abs(penetration_strain) ** (1.5)
        k_contact[idx_penetrate] += k_contact_temp[idx_penetrate]
        contact_force = k_contact * normalized_distance_vector
        return contact_force,idx_penetrate


"""
Friction Blocks
------------------------------------------------------------------------------------------------------------------------------------------
"""
class FrictionBlock:
    """
    Base class for computing friction for interaction classes, this base class applies no friction
    """
    def __init__(self) -> None:
        pass
    
    def compute_friction(self,rod_one,rod_two,index_one,index_two,contact_force):
        return np.zeros_like(contact_force)

class ViscousDampingWithSlidingFriction(FrictionBlock):
    """
    Class for computing viscous damping with sliding friction for interaction classes
    """
    def __init__(self,friction_coefficient,velocity_damping_coefficient) -> None:
        self.friction_coefficient = friction_coefficient
        self.velocity_damping_coefficient = velocity_damping_coefficient
    
    def compute_friction(self,rod_one,rod_two,index_one,index_two,contact_force,normalized_distance_vector):
        friction_force = self.viscous_damping_with_sliding_friction(
                            self.velocity_damping_coefficient,
                            self.friction_coefficient,
                            contact_force,
                            rod_one.velocity_collection,
                            rod_two.velocity_collection,
                            index_one,
                            index_two,
                            normalized_distance_vector)
        return friction_force

    @staticmethod
    @njit(cache=True)
    def viscous_damping_with_sliding_friction(
        velocity_damping_coefficient,
        friction_coefficient,
        contact_force,
        rod_one_velocity_collection,
        rod_two_velocity_collection,
        index_one,
        index_two,
        normalized_distance_vector,
    ):
        rod_one_element_velocity = 0.5 * (
            rod_one_velocity_collection[:, index_one]
            + rod_one_velocity_collection[:, index_one + 1]
        )
        rod_two_element_velocity = 0.5 * (
            rod_two_velocity_collection[:, index_two]
            + rod_two_velocity_collection[:, index_two + 1]
        )

        relative_velocity = rod_two_element_velocity - rod_one_element_velocity
        normal_relative_velocity_vector = (
                    _batch_dot(relative_velocity, normalized_distance_vector)
                    * normalized_distance_vector
                )
        # Compute friction
        slip_interpenetration_velocity = (
            relative_velocity - normal_relative_velocity_vector
        )
        slip_interpenetration_velocity_mag = _batch_norm(slip_interpenetration_velocity)
        slip_interpenetration_velocity_blockized = slip_interpenetration_velocity / (
            slip_interpenetration_velocity_mag + 1e-14
        )

        # Compute Coulombic friction
        coulombic_friction_force = friction_coefficient * _batch_norm(contact_force)

        # Compare damping force in slip direction and kinetic friction and minimum is the friction force.
        # Compute friction force in the slip direction.
        damping_force_in_slip_direction = (
            velocity_damping_coefficient * slip_interpenetration_velocity_mag
        )
        friction_force = (
            np.minimum(damping_force_in_slip_direction, coulombic_friction_force)
            * slip_interpenetration_velocity_blockized
        )
        return friction_force

"""
Torque Blocks
------------------------------------------------------------------------------------------------------------------------------------------
"""

class TorqueBlock:
    """
    Base class for computing torques for interaction classes, this base class applies no torque
    """
    def __init__(self) -> None:
        pass
    
    def compute_torque(self,spring_force,rod_one,rod_two,index_one,index_two):
        return np.zeros_like(spring_force),np.zeros_like(spring_force)

class Surface2SurfaceOrientationPreservingTorque:
    """
    Class for computing torques to preserve initial surface to surface orientation for interaction classes.
    Can only be used with the Surface2SurfaceDistance block
    """
    def __init__(self) -> None:
        pass
    
    def compute_torque(self,distance_block,spring_force,rod_one,rod_two,index_one,index_two):
        torque_on_rod_one_material_frame,torque_on_rod_two_material_frame = self.orientation_preserving_torque(
                                                                            distance_block.rod_one_rd2,
                                                                            distance_block.rod_two_rd2,
                                                                            spring_force,
                                                                            rod_one.director_collection,
                                                                            rod_two.director_collection,
                                                                            index_one,
                                                                            index_two)
        return torque_on_rod_one_material_frame,torque_on_rod_two_material_frame

    @staticmethod
    @njit(cache=True)
    def orientation_preserving_torque(rod_one_rd2,rod_two_rd2,spring_force,rod_one_director_collection,rod_two_director_collection,index_one,index_two):
        # Compute torques due to the connection forces
        torque_on_rod_one = _batch_cross(rod_one_rd2, spring_force)
        torque_on_rod_two = _batch_cross(rod_two_rd2, -spring_force)

        torque_on_rod_one_material_frame = _batch_matvec(
            rod_one_director_collection[:, :, index_one], torque_on_rod_one
        )
        torque_on_rod_two_material_frame = _batch_matvec(
            rod_two_director_collection[:, :, index_two], torque_on_rod_two
        )
        return torque_on_rod_one_material_frame,torque_on_rod_two_material_frame

class InteractionBlockCollection:
        """
        Interaction block collection class.
        For storing a collection of interaction blocks
        """
        def __init__(
            self,
            distance_block,
            adhesion_block:AdhesionBlock,
            contact_block:ContactBlock,
            friction_block:FrictionBlock,
            torque_block:TorqueBlock) -> None:
            
            Check.condition(issubclass(distance_block,DistanceBlock),ValueError,"Must pass a class derived from DistanceBlock not an instance")
            self.distance_block = distance_block
            self.adhesion_block = adhesion_block
            self.contact_block = contact_block
            self.friction_block = friction_block
            self.torque_block = torque_block