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



# def get_connection_vector_straight_straight_rod_with_rest_matrix(
#     rod_one,
#     rod_two,
#     rod_one_idx,
#     rod_two_idx,
# ):
#     rod_one_start_idx, rod_one_end_idx = rod_one_idx
#     rod_two_start_idx, rod_two_end_idx = rod_two_idx

#     # Compute rod element positions
#     rod_one_element_position = 0.5 * (
#         rod_one.position_collection[..., 1:] + rod_one.position_collection[..., :-1]
#     )
#     rod_one_element_position = rod_one_element_position[
#         :, rod_one_start_idx:rod_one_end_idx
#     ]
#     rod_two_element_position = 0.5 * (
#         rod_two.position_collection[..., 1:] + rod_two.position_collection[..., :-1]
#     )
#     rod_two_element_position = rod_two_element_position[
#         :, rod_two_start_idx:rod_two_end_idx
#     ]

#     # Lets get the distance between rod elements
#     distance_vector_rod_one_to_rod_two = (
#         rod_two_element_position - rod_one_element_position
#     )
#     distance_vector_rod_one_to_rod_two_norm = _batch_norm(
#         distance_vector_rod_one_to_rod_two
#     )
#     distance_vector_rod_one_to_rod_two /= distance_vector_rod_one_to_rod_two_norm

#     distance_vector_rod_two_to_rod_one = -distance_vector_rod_one_to_rod_two

#     rod_one_direction_vec_in_material_frame = _batch_matvec(
#         rod_one.director_collection[:, :, rod_one_start_idx:rod_one_end_idx],
#         distance_vector_rod_one_to_rod_two,
#     )
#     rod_two_direction_vec_in_material_frame = _batch_matvec(
#         rod_two.director_collection[:, :, rod_two_start_idx:rod_two_end_idx],
#         distance_vector_rod_two_to_rod_one,
#     )

#     offset_btw_rods = distance_vector_rod_one_to_rod_two_norm - (
#         rod_one.radius[rod_one_start_idx:rod_one_end_idx]
#         + rod_two.radius[rod_two_start_idx:rod_two_end_idx]
#     )

#     rest_rotation_matrix = _batch_matmul(
#         rod_one.director_collection.copy(),
#         _batch_matrix_transpose(rod_two.director_collection.copy()),
#     )

#     return (
#         rod_one_direction_vec_in_material_frame,
#         rod_two_direction_vec_in_material_frame,
#         offset_btw_rods,
#         rest_rotation_matrix,
#     )



# class Center2CenterClosestConnection(FreeJoint):
#     """
#     TODO: documentation
#     """

#     def __init__(
#         self,
#         k,
#         k_neighbor,
#         nu,
#         k_repulsive,
#         friction_coefficient,
#         velocity_damping_coefficient,
#         separation_distance,
#         decay_factor,
#         separation_distance_neighbor,
#         decay_factor_neighbor,
#         sliding_range,
#         **kwargs,
#     ):
#         super().__init__(np.array(k), np.array(nu))
#         self.k_repulsive = np.array(k_repulsive)
#         self.k_neighbor = np.array(k_neighbor)
#         self.friction_coefficient = np.array(friction_coefficient)
#         self.velocity_damping_coefficient = np.array(velocity_damping_coefficient)
#         self.separation_distance = np.array(separation_distance)
#         self.decay_factor = np.array(decay_factor)
#         self.separation_distance_neighbor = np.array(separation_distance_neighbor)
#         self.decay_factor_neighbor = np.array(decay_factor_neighbor)
#         self.sliding_range = np.array(sliding_range)
#         #primary adhesion
#         self.reference_index_two_primary = np.zeros_like(self.k,dtype=np.int64)
#         self.reference_distance_primary = np.zeros_like(self.k,dtype=np.float64)
#         #secondary adhesion
#         self.reference_index_two_secondary = np.zeros_like(self.k,dtype=np.int64)
#         self.reference_distance_secondary = np.zeros_like(self.k,dtype=np.float64)
#         self.first_time = True

#     # Apply force is same as free joint
#     def apply_forces(self, rod_one, index_one, rod_two, index_two):
#         # TODO: documentation
#         self.reference_index_two_primary,self.reference_distance_primary,self.reference_index_two_secondary,self.reference_distance_secondary = self._apply_forces(
#             self.first_time,
#             self.k,
#             self.k_neighbor,
#             self.k_repulsive,
#             self.friction_coefficient,
#             self.velocity_damping_coefficient,
#             self.separation_distance,
#             self.decay_factor,
#             self.separation_distance_neighbor,
#             self.decay_factor_neighbor,
#             self.sliding_range,
#             index_one,
#             index_two,
#             self.reference_index_two_primary,
#             self.reference_distance_primary,
#             self.reference_index_two_secondary,
#             self.reference_distance_secondary,
#             rod_one.position_collection,
#             rod_two.position_collection,
#             rod_one.velocity_collection,
#             rod_two.velocity_collection,
#             rod_one.omega_collection,
#             rod_two.omega_collection,
#             rod_one.radius,
#             rod_two.radius,
#             rod_one.external_forces,
#             rod_two.external_forces,
#             rod_one.shear_matrix,
#         )

#     @staticmethod
#     @njit(cache=True)
#     def _apply_forces(
#         first_time,
#         k,
#         k_neighbor,
#         k_repulsive,
#         friction_coefficient,
#         velocity_damping_coefficient,
#         separation_distance,
#         decay_factor,
#         separation_distance_neighbor,
#         decay_factor_neighbor,
#         sliding_range,
#         index_one,
#         index_two,
#         reference_index_two_primary,
#         reference_distance_primary,
#         reference_index_two_secondary,
#         reference_distance_secondary,
#         rod_one_position_collection,
#         rod_two_position_collection,
#         rod_one_velocity_collection,
#         rod_two_velocity_collection,
#         rod_one_omega_collection,
#         rod_two_omega_collection,
#         rod_one_radius,
#         rod_two_radius,
#         rod_one_external_forces,
#         rod_two_external_forces,
#         rod_one_shear_matrix,
#     ):
#         index_two_min_value  = np.min(index_two)
#         index_two_max_value  = np.max(index_two)
#         # Compute element positions
#         rod_one_element_position = 0.5 * (
#             rod_one_position_collection[:, index_one]
#             + rod_one_position_collection[:, index_one + 1]
#         )

#         rod_one_element_velocity = 0.5 * (
#             rod_one_velocity_collection[:, index_one]
#             + rod_one_velocity_collection[:, index_one + 1]
#         )

#         force_factor_array_primary = np.ones_like(index_two,dtype=np.float64) #this will always be one
#         force_factor_array_secondary = np.ones_like(index_two,dtype=np.float64) #this will be zero if there is no secondary connection
#         minimum_index_two,_minimum_distance = find_minimum_index_two(
#             index_one,
#             index_two,
#             index_two_min_value,
#             index_two_max_value,
#             sliding_range,
#             rod_two_position_collection,
#             rod_one_element_position,
#         )

#         for j in range(index_two.shape[0]):
#             #update primary and secondary adhesion if element slid to a new position
#             if abs(minimum_index_two[j]-reference_index_two_primary[j])>=1.0:  
#                 # print("sliding at element ", j)            
#                 if first_time:
#                     rod_two_element_position_j = 0.5 * (
#                         rod_two_position_collection[:, minimum_index_two[j]]
#                         + rod_two_position_collection[:, minimum_index_two[j] + 1]
#                     )
#                     #compute primary and secondary adhesion for first time
#                     reference_distance_primary[j] = np.linalg.norm(rod_two_element_position_j-rod_one_element_position[:,j])#minimum_distance[j] 
#                     reference_index_two_primary[j] = minimum_index_two[j] #update primary reference to the new minimum position

#                     #secondary adhesion (will be either be below or above primary)
#                     reference_index_two_below = max(reference_index_two_primary[j] - 1,index_two_min_value)
#                     reference_index_two_above = min(reference_index_two_primary[j] + 1,index_two_max_value)

#                     rod_two_element_position_below = 0.5 * (
#                         rod_two_position_collection[:, reference_index_two_below]
#                         + rod_two_position_collection[:, reference_index_two_below + 1]
#                     )

#                     rod_two_element_position_above = 0.5 * (
#                         rod_two_position_collection[:, reference_index_two_above]
#                         + rod_two_position_collection[:, reference_index_two_above + 1]
#                     )

#                     above_and_below_distance = np.array([np.linalg.norm(rod_two_element_position_above-rod_one_element_position[:,j]),np.linalg.norm(rod_two_element_position_below-rod_one_element_position[:,j])])
#                     above_and_below_idx = np.array([reference_index_two_above,reference_index_two_below])
#                     above_or_below_closest = np.argmin(above_and_below_distance) #chooses the closest
#                     #store closest to primary as secondary
#                     reference_distance_secondary[j] = above_and_below_distance[above_or_below_closest]
#                     reference_index_two_secondary[j] = above_and_below_idx[above_or_below_closest]
#                     force_factor_array_secondary[j] = abs(reference_index_two_secondary[j]-reference_index_two_primary[j]) #will be zero if it is the same as primary and one otherwise
#                     first_time = False #no need to redo this calculation for each timestep
#                 else:
#                     #old primary will be new secondary
#                     reference_index_two_secondary[j] = reference_index_two_primary[j]
#                     reference_distance_secondary[j] = reference_distance_primary[j] #this stores old primary reference distance instead of recalculating it
                    
#                     #new primary will be new minimum
#                     reference_index_two_primary[j] = minimum_index_two[j] #update primary reference to the new minimum position
#                     rod_two_element_position_j = 0.5 * (
#                         rod_two_position_collection[:, minimum_index_two[j]]
#                         + rod_two_position_collection[:, minimum_index_two[j] + 1]
#                     )
#                     reference_distance_primary[j] = np.linalg.norm(rod_two_element_position_j-rod_one_element_position[:,j])#minimum_distance[j] 
#                     # reference_distance_primary[j] = minimum_distance[j]
#                     force_factor_array_secondary[j] = abs(reference_index_two_secondary[j]-reference_index_two_primary[j]) #will be zero if it is the same as primary and one otherwise



#         #compute distance to elements below and above primary and find closest out of the two
#         reference_index_two_below = np.maximum(index_two-1, index_two_min_value*np.ones(index_two.shape,dtype=np.int64))
#         reference_index_two_above = np.minimum(index_two+1, index_two_max_value*np.ones(index_two.shape,dtype=np.int64))

#         rod_two_element_position_below = 0.5 * (
#             rod_two_position_collection[:, reference_index_two_below]
#             + rod_two_position_collection[:, reference_index_two_below + 1]
#         )

#         rod_two_element_position_above = 0.5 * (
#             rod_two_position_collection[:, reference_index_two_above]
#             + rod_two_position_collection[:, reference_index_two_above + 1]
#         )

#         above_and_below_distance_matrix = np.zeros((2,index_two.shape[0]))
#         above_and_below_distance_matrix[0,:] = _batch_norm(rod_two_element_position_above-rod_one_element_position)
#         above_and_below_distance_matrix[1,:] = _batch_norm(rod_two_element_position_below-rod_one_element_position)
#         above_and_below_idx = np.zeros((2,index_two.shape[0])) #np.array([reference_index_two_above,reference_index_two_below])
#         above_and_below_idx[0,:] = reference_index_two_above
#         above_and_below_idx[1,:] = reference_index_two_below
#         above_or_below_closest = np.argmin(above_and_below_distance_matrix,axis=0) #chooses the closest out of above and below

#         for j in range(index_two.shape[0]):
#             current_closest_idx = above_and_below_idx[above_or_below_closest[j],j] #gives idx of current closest in index 2
#             if abs(current_closest_idx-reference_index_two_secondary[j])>=1:  #update secondary adhesion if a different element is closer than reference
#                 reference_index_two_secondary[j] = current_closest_idx
#                 reference_distance_secondary[j] = above_and_below_distance_matrix[above_or_below_closest[j],j]
#                 force_factor_array_secondary[j] = abs(reference_index_two_secondary[j]-reference_index_two_primary[j]) #will be zero if it is the same as primary and one otherwise

                

          
#         # print("Average slip value:", np.mean(index_two - minimum_index_two))
#         #add primary element contribution
#         rod_one_external_forces[:],rod_two_external_forces[:] = add_force_contribution(
#             index_one,
#             reference_index_two_primary,
#             reference_distance_primary,
#             rod_one_element_position,
#             rod_one_element_velocity,
#             rod_two_position_collection,
#             rod_two_velocity_collection,
#             rod_one_radius,
#             rod_two_radius,
#             rod_one_omega_collection,
#             rod_two_omega_collection,
#             k,
#             k_repulsive,
#             separation_distance,
#             decay_factor,
#             friction_coefficient,
#             velocity_damping_coefficient,
#             force_factor_array_primary,
#             rod_one_external_forces,
#             rod_two_external_forces,
#             )
        
#         #add secondary contribution
#         rod_one_external_forces[:],rod_two_external_forces[:] = add_force_contribution(
#             index_one,
#             reference_index_two_secondary,
#             reference_distance_secondary,
#             rod_one_element_position,
#             rod_one_element_velocity,
#             rod_two_position_collection,
#             rod_two_velocity_collection,
#             rod_one_radius,
#             rod_two_radius,
#             rod_one_omega_collection,
#             rod_two_omega_collection,
#             k_neighbor,
#             k_repulsive,
#             separation_distance_neighbor,
#             decay_factor_neighbor,
#             friction_coefficient,
#             velocity_damping_coefficient,
#             force_factor_array_secondary,
#             rod_one_external_forces,
#             rod_two_external_forces,
#         )
            
#         return reference_index_two_primary,reference_distance_primary,reference_index_two_secondary,reference_distance_secondary

# @njit(cache=True)
# def find_minimum_index_two(
#     index_one,
#     index_two,
#     index_two_min_value,
#     index_two_max_value,
#     sliding_range,
#     rod_two_position_collection,
#     rod_one_element_position,
# ):
#     minimum_index_two = np.zeros_like(index_two)
#     sliding_distance_matrix = np.zeros((2 * sliding_range[0] + 1,index_two.shape[0]))
#     for offset in range(-sliding_range[0],sliding_range[0]+1):
#         sliding_idx_2 = np.minimum(np.maximum(index_two + offset, index_two_min_value*np.ones(index_two.shape,dtype=np.int64)), index_two_max_value*np.ones(index_two.shape,dtype=np.int64))
#         rod_two_element_position = 0.5 * (
#             rod_two_position_collection[:, sliding_idx_2]
#             + rod_two_position_collection[:, sliding_idx_2 + 1]
#         )
#         sliding_distance_matrix[sliding_range[0] + offset,:] = _batch_norm(rod_two_element_position - rod_one_element_position[:,index_one])
#     minimum_distance_idx = np.argmin(sliding_distance_matrix,axis=0)
#     minimum_distance = np.zeros_like(index_two,dtype=np.float64)
#     for i in range(index_two.shape[0]):
#         minimum_distance[i] = sliding_distance_matrix[minimum_distance_idx[i],i]
#     closest_element_offset = minimum_distance_idx-sliding_range[0] #which of the elements in the sliding range is closest
#     minimum_index_two[:] = np.minimum(np.maximum(index_two + closest_element_offset, index_two_min_value*np.ones(index_two.shape,dtype=np.int64)), index_two_max_value*np.ones(index_two.shape,dtype=np.int64))
#     return minimum_index_two,minimum_distance


# @njit(cache=True)
# def add_force_contribution(
#     index_one,
#     reference_index_two,
#     reference_distance,
#     rod_one_element_position,
#     rod_one_element_velocity,
#     rod_two_position_collection,
#     rod_two_velocity_collection,
#     rod_one_radius,
#     rod_two_radius,
#     rod_one_omega_collection,
#     rod_two_omega_collection,
#     k,
#     k_repulsive,
#     separation_distance,
#     decay_factor,
#     friction_coefficient,
#     velocity_damping_coefficient,
#     force_factor_array,
#     rod_one_external_forces,
#     rod_two_external_forces,
# ):

#     rod_two_element_position = 0.5 * (
#         rod_two_position_collection[:, reference_index_two]
#         + rod_two_position_collection[:, reference_index_two + 1]
#     )

#     # Damping force
#     rod_two_element_velocity = 0.5 * (
#         rod_two_velocity_collection[:, reference_index_two]
#         + rod_two_velocity_collection[:, reference_index_two + 1]
#     )

#     # Compute spring force between two rods
#     distance_vector = rod_two_element_position - rod_one_element_position

#     distance = _batch_norm(distance_vector)

#     normalized_distance_vector = np.zeros((distance_vector.shape))

#     penetration_strain = distance - (
#         rod_one_radius[index_one] + rod_two_radius[reference_index_two]
#     )

#     np.round_(penetration_strain, 12, penetration_strain)
#     # print("mean pentration",np.mean(penetration_strain))

#     idx_nonzero_distance = np.where((distance >= 1e-12))[0]
#     normalized_distance_vector[..., idx_nonzero_distance] = (
#         distance_vector[..., idx_nonzero_distance] / distance[idx_nonzero_distance]
#     )

#     delta = (distance - reference_distance)

#     idx_separate = np.where(delta > 0)[0]
#     k_adhesion = np.zeros(index_one.shape[0])
#     # print(np.mean(k * penetration_strain * (penetration_strain  <= separation_distance))-np.mean(k * penetration_strain))
#     k_adhesion_temp = k * delta * (delta <= separation_distance)
#     k_adhesion_temp += (
#         k
#         * (separation_distance)
#         * np.exp(-(delta  - separation_distance) / decay_factor)
#         * (delta > separation_distance)
#     )
#     k_adhesion[idx_separate] += k_adhesion_temp[
#         idx_separate
#     ]  # only apply force when they are separate
#     spring_force = k_adhesion_temp * normalized_distance_vector

#     # Compute contact forces. Contact forces are applied in the case one rod penetrates to the other, in that case
#     # we apply a repulsive force. Later on these repulsive forces are used to move rods apart from each other and
#     # as a pressure force.

#     idx_penetrate = np.where(penetration_strain <= 0)[0]
#     k_contact = np.zeros(index_one.shape[0])
#     k_contact_temp = -k_repulsive * np.abs(penetration_strain) ** (1.5)
#     k_contact[idx_penetrate] += k_contact_temp[idx_penetrate]
#     contact_force = k_contact * normalized_distance_vector

#     # Add contact forces
#     total_force = contact_force + spring_force

#     relative_velocity = (
#         rod_two_element_velocity
#         + _batch_cross(
#             -rod_two_radius[reference_index_two] * normalized_distance_vector,
#             rod_two_omega_collection[:, reference_index_two],
#         )
#     ) - (
#         rod_one_element_velocity
#         + _batch_cross(
#             rod_one_radius[index_one] * normalized_distance_vector,
#             rod_one_omega_collection[:, index_one],
#         )
#     )
#     normal_relative_velocity_vector = (
#         _batch_dot(relative_velocity, normalized_distance_vector)
#         * normalized_distance_vector
#     )
#     # Compute friction
#     slip_interpenetration_velocity = (
#         relative_velocity - normal_relative_velocity_vector
#     )
#     slip_interpenetration_velocity_mag = _batch_norm(slip_interpenetration_velocity)
#     slip_interpenetration_velocity_blockized = slip_interpenetration_velocity / (
#         slip_interpenetration_velocity_mag + 1e-14
#     )

#     # Compute Coulombic friction
#     coulombic_friction_force = friction_coefficient * _batch_norm(contact_force)

#     # Compare damping force in slip direction and kinetic friction and minimum is the friction force.
#     # Compute friction force in the slip direction.
#     damping_force_in_slip_direction = (
#         velocity_damping_coefficient * slip_interpenetration_velocity_mag
#     )
#     friction_force = (
#         np.minimum(damping_force_in_slip_direction, coulombic_friction_force)
#         * slip_interpenetration_velocity_blockized
#     )
#     # Update contact force
#     total_force += friction_force
    
#     #apply force factor correction
#     total_force *= force_factor_array

#     # Re-distribute forces from elements to nodes.
#     block_size = index_one.shape[0]

#     for k in range(block_size):
#         rod_one_external_forces[0, index_one[k]] += 0.5 * total_force[0, k]
#         rod_one_external_forces[1, index_one[k]] += 0.5 * total_force[1, k]
#         rod_one_external_forces[2, index_one[k]] += 0.5 * total_force[2, k]
#         rod_one_external_forces[0, index_one[k] + 1] += 0.5 * total_force[0, k]
#         rod_one_external_forces[1, index_one[k] + 1] += 0.5 * total_force[1, k]
#         rod_one_external_forces[2, index_one[k] + 1] += 0.5 * total_force[2, k]

#         rod_two_external_forces[0, reference_index_two[k]] -= 0.5 * total_force[0, k]
#         rod_two_external_forces[1, reference_index_two[k]] -= 0.5 * total_force[1, k]
#         rod_two_external_forces[2, reference_index_two[k]] -= 0.5 * total_force[2, k]

#         rod_two_external_forces[0, reference_index_two[k] + 1] -= (
#             0.5 * total_force[0, k]
#         )
#         rod_two_external_forces[1,reference_index_two[k] + 1] -= (
#             0.5 * total_force[1, k]
#         )
#         rod_two_external_forces[2, reference_index_two[k] + 1] -= (
#             0.5 * total_force[2, k]
#         )
#     return rod_one_external_forces,rod_two_external_forces


