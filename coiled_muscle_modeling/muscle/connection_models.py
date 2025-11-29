from elastica import *
import numpy as np
from svt import Check
from coiled_muscle_modeling.muscle.interaction_classes import (
    FixedElementParallelConnection,
)
from coiled_muscle_modeling.muscle.interaction_blocks import (
    InteractionBlockCollection
)
from coiled_muscle_modeling.muscle.property_base import (HierarchicalMuscleBase,)
from numba import njit

class MultiFixedElementParallelConnectionModel(HierarchicalMuscleBase.NoInteractionModel):
    def __init__(
        self,
        central_connection_blocks:InteractionBlockCollection,
        neighbor_connection_blocks:InteractionBlockCollection,
        n_neighbors:int,
        ) -> None:
        super().__init__()
        self.central_connection_blocks = central_connection_blocks
        self.neighbor_connection_blocks = neighbor_connection_blocks
        self.n_neighbors = n_neighbors
        
    def connect_rods(self,simulation,rod_id_pairs,muscle_rods,n_elem):
        """
        Apply a multi connection model between muscle fibers in muscle in simulation.
        central connection is based on self.central_connection
        neighboring connections are based on self.neighbor_connection

        Parameters
        ----------
        simulation :
            Elastica Simulation
        Returns
        -------

        """
        central_connection_blocks = self.central_connection_blocks
        class CenterConnection(FixedElementParallelConnection):
            def __init__(self,rod_one,rod_two,**kwargs) -> None:
                FixedElementParallelConnection.__init__(
                        self,
                        distance_block=central_connection_blocks.distance_block(rod_one=rod_one,rod_two=rod_two),
                        adhesion_block=central_connection_blocks.adhesion_block,
                        contact_block=central_connection_blocks.contact_block,
                        friction_block =central_connection_blocks.friction_block,
                        torque_block =central_connection_blocks.torque_block,
                )
        
        neighbor_connection_blocks = self.neighbor_connection_blocks
        class NeighborConnection(FixedElementParallelConnection):
            def __init__(self,rod_one,rod_two,**kwargs) -> None:
                FixedElementParallelConnection.__init__(
                    self,
                    distance_block= neighbor_connection_blocks.distance_block(rod_one=rod_one,rod_two=rod_two),
                    adhesion_block= neighbor_connection_blocks.adhesion_block,
                    contact_block= neighbor_connection_blocks.contact_block,
                    friction_block = neighbor_connection_blocks.friction_block,
                    torque_block = neighbor_connection_blocks.torque_block,
                )

        for pair in rod_id_pairs:
            simulation.connect(
                first_rod=muscle_rods[pair[0]],
                second_rod=muscle_rods[pair[1]],
                first_connect_idx=list(range(n_elem)),
                second_connect_idx=list(range(n_elem)),
            ).using(
                CenterConnection,
                rod_one = muscle_rods[pair[0]],
                rod_two = muscle_rods[pair[1]],
            )
            for i in range(self.n_neighbors):
                simulation.connect(
                    first_rod=muscle_rods[pair[0]],
                    second_rod=muscle_rods[pair[1]],
                    first_connect_idx=list(range(i+1,n_elem)),
                    second_connect_idx=list(range(n_elem-i-1)),
                ).using(
                NeighborConnection,
                rod_one = muscle_rods[pair[0]],
                rod_two = muscle_rods[pair[1]],
                )
                simulation.connect(
                    first_rod=muscle_rods[pair[0]],
                    second_rod=muscle_rods[pair[1]],
                    first_connect_idx=list(range(n_elem-i-1)),
                    second_connect_idx=list(range(i+1,n_elem)),
                ).using(
                NeighborConnection,
                rod_one = muscle_rods[pair[0]],
                rod_two = muscle_rods[pair[1]],
             )

# #quick test
# def connect_muscle_rods(self, simulation, connection_settings):
#     """Apply parallel connection to adjacent rods to muscle rods in simulation.

#     Parameters
#     ----------
#     simulation :
#         Elastica Simulation
#     Returns
#     -------

#     """
#     if len(self.rod_ids) > 1:
#         rod_id_pairs = [
#             (a, b)
#             for idx, a in enumerate(self.rod_ids)
#             for b in self.rod_ids[idx + 1 :]
#         ]

#         # Connect the three fibers in each supercoil
#         # k_val = 6e0# 1.5e2
#         # k_repulsive_val = 1e1#1e1

#         for pair in rod_id_pairs:
#             (
#                 rod_one_direction_vec_in_material_frame,
#                 rod_two_direction_vec_in_material_frame,
#                 offset_btw_rods,
#                 rest_matrix,
#             ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
#                 self.muscle_rods[pair[0]],
#                 self.muscle_rods[pair[1]],
#                 (0, self.n_elem),
#                 (0, self.n_elem),
#             )
#             print("parallel",np.mean(offset_btw_rods)*1000)

#             for elem in range(self.n_elem):
#                 #parallel connection
#                 simulation.connect(
#                     first_rod=self.muscle_rods[pair[0]],
#                     second_rod=self.muscle_rods[pair[1]],
#                     first_connect_idx=elem,
#                     second_connect_idx=elem,
#                 ).using(
#                     SurfaceJointSideBySide,
#                     k=connection_settings.k_val_list[0]* self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem
#                             ],
#                     nu=connection_settings.nu,
#                     k_repulsive=connection_settings.k_repulsive_val* self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem
#                             ],
#                     friction_coefficient=connection_settings.friction_coefficient,
#                     velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#                     separation_distance = connection_settings.separation_distance_list[0],
#                     decay_factor = connection_settings.decay_factor_list[0],
#                     rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame[
#                         :, elem
#                     ],
#                     rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame[
#                         :, elem
#                     ],
#                     offset_btw_rods=offset_btw_rods[elem],
#                     rest_rotation_matrix=rest_matrix[:, :, elem],
#                 )

#                 #center to center connection
#                 simulation.connect(
#                     first_rod=self.muscle_rods[pair[0]],
#                     second_rod=self.muscle_rods[pair[1]],
#                     first_connect_idx=elem,
#                     second_connect_idx=elem,
#                 ).using(
#                     Center2CenterParallelConnection,
#                     k=connection_settings.k_val_list[1]* self.muscle_rods[pair[0]].shear_matrix[
#                         2, 2, elem
#                     ],
#                     nu=connection_settings.nu,
#                     k_repulsive=connection_settings.k_repulsive_val
#                     * self.muscle_rods[pair[0]].shear_matrix[
#                         2, 2, elem
#                     ],
#                     friction_coefficient=connection_settings.friction_coefficient,
#                     velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#                     separation_distance = connection_settings.separation_distance_list[1],
#                     decay_factor = connection_settings.decay_factor_list[1],
#                     rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame[
#                         :, elem
#                     ],
#                     rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame[
#                         :, elem
#                     ],
#                     offset_btw_rods=offset_btw_rods[elem],
#                     rest_rotation_matrix=rest_matrix[:, :, elem],
#                 )
                    


# #other sliding model
# def connect_muscle_rods(self, simulation, connection_settings):
#     """Apply parallel connection to adjacent rods to muscle rods in simulation.

#     Parameters
#     ----------
#     simulation :
#         Elastica Simulation
#     Returns
#     -------

#     """
#     if len(self.rod_ids) > 1:
#         rod_id_pairs = [
#             (a, b)
#             for idx, a in enumerate(self.rod_ids)
#             for b in self.rod_ids[idx + 1 :]
#         ]

#         # Connect the three fibers in each supercoil

#         for pair in rod_id_pairs:
#             for elem in range(self.n_elem):
#                 simulation.connect(
#                     first_rod=self.muscle_rods[pair[0]],
#                     second_rod=self.muscle_rods[pair[1]],
#                     first_connect_idx=elem,
#                     second_connect_idx=elem,
#                 ).using(
#                     Center2CenterClosestConnection,
#                     k=connection_settings.k_val_list[0]* self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem
#                             ],
#                     k_neighbor=connection_settings.k_val_list[1]* self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem
#                             ],
#                     nu=connection_settings.nu,
#                     k_repulsive=connection_settings.k_repulsive_val* self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem
#                             ],
#                     friction_coefficient=connection_settings.friction_coefficient,
#                     velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#                     separation_distance = connection_settings.separation_distance_list[0],
#                     decay_factor = connection_settings.decay_factor_list[0],
#                     separation_distance_neighbor = connection_settings.separation_distance_list[1],
#                     decay_factor_neighbor = connection_settings.decay_factor_list[1],
#                     sliding_range = connection_settings.sliding_range,
#                 )
#             # for i in range(connection_settings.connection_range):
#             #     if elem > i:
#             #         simulation.connect(
#             #             first_rod=self.muscle_rods[pair[0]],
#             #             second_rod=self.muscle_rods[pair[1]],
#             #             first_connect_idx=elem,
#             #             second_connect_idx=elem - i - 1,
#             #         ).using(
#             #             Center2CenterClosestConnection,
#             #             k=connection_settings.k_val_list[1]* self.muscle_rods[pair[0]].shear_matrix[
#             #                 2, 2, elem - i - 1
#             #             ],
#             #             nu=connection_settings.nu,
#             #             k_repulsive=connection_settings.k_repulsive_val
#             #             * self.muscle_rods[pair[0]].shear_matrix[
#             #                 2, 2, elem - i - 1
#             #             ],
#             #             friction_coefficient=connection_settings.friction_coefficient,
#             #             velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#             #             separation_distance = connection_settings.separation_distance_list[1],
#             #             decay_factor = connection_settings.decay_factor_list[1],
#             #             sliding_range = connection_settings.sliding_range,
#             #         )
#             #     if elem < self.n_elem - 1 - i:
#             #         simulation.connect(
#             #             first_rod=self.muscle_rods[pair[0]],
#             #             second_rod=self.muscle_rods[pair[1]],
#             #             first_connect_idx=elem,
#             #             second_connect_idx=elem + 1 + i,
#             #         ).using(
#             #             Center2CenterClosestConnection,
#             #             k=connection_settings.k_val_list[1]* self.muscle_rods[pair[0]].shear_matrix[
#             #                 2, 2, elem
#             #             ],
#             #             nu=connection_settings.nu,
#             #             k_repulsive=connection_settings.k_repulsive_val* self.muscle_rods[pair[0]].shear_matrix[
#             #                 2, 2, elem
#             #             ],
#             #             friction_coefficient=connection_settings.friction_coefficient,
#             #             velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#             #             separation_distance = connection_settings.separation_distance_list[1],
#             #             decay_factor = connection_settings.decay_factor_list[1],
#             #             sliding_range = connection_settings.sliding_range,
#             #         )

# def connect_muscle_rods(self, simulation, connection_settings):
#     """Apply parallel connection to adjacent rods to muscle rods in simulation.


#     Parameters
#     ----------
#     simulation :
#         Elastica Simulation
#     Returns
#     -------

#     """
#     if len(self.rod_ids) > 1:
#         rod_id_pairs = [
#             (a, b)
#             for idx, a in enumerate(self.rod_ids)
#             for b in self.rod_ids[idx + 1 :]
#         ]

#         # Connect the three fibers in each supercoil
#         # k_val = 6e0# 1.5e2
#         # k_repulsive_val = 1e1#1e1
#         rod_one_direction_vec_in_material_frame_above = {}
#         rod_one_direction_vec_in_material_frame_below = {}
#         rod_two_direction_vec_in_material_frame_above = {}
#         rod_two_direction_vec_in_material_frame_below = {}
#         offset_btw_rods_above = {}
#         offset_btw_rods_below = {}
#         rest_matrix_above = {}
#         rest_matrix_below = {}

#         for pair in rod_id_pairs:
#             (
#                 rod_one_direction_vec_in_material_frame,
#                 rod_two_direction_vec_in_material_frame,
#                 offset_btw_rods,
#                 rest_matrix,
#             ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
#                 self.muscle_rods[pair[0]],
#                 self.muscle_rods[pair[1]],
#                 (0, self.n_elem),
#                 (0, self.n_elem),
#             )
#             print("parallel", np.mean(offset_btw_rods) * 1000)
#             for i in range(connection_settings.connection_range):
#                 (
#                     rod_one_direction_vec_in_material_frame_above[(pair, i)],
#                     rod_two_direction_vec_in_material_frame_above[(pair, i)],
#                     offset_btw_rods_above[(pair, i)],
#                     rest_matrix_above[(pair, i)],
#                 ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
#                     self.muscle_rods[pair[0]],
#                     self.muscle_rods[pair[1]],
#                     (0, self.n_elem - 1 - i),
#                     (1 + i, self.n_elem),
#                 )
#                 print("above", np.mean(offset_btw_rods_above[(pair, i)]) * 1000)
#                 (
#                     rod_one_direction_vec_in_material_frame_below[(pair, i)],
#                     rod_two_direction_vec_in_material_frame_below[(pair, i)],
#                     offset_btw_rods_below[(pair, i)],
#                     rest_matrix_below[(pair, i)],
#                 ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
#                     self.muscle_rods[pair[0]],
#                     self.muscle_rods[pair[1]],
#                     (1 + i, self.n_elem),
#                     (0, self.n_elem - 1 - i),
#                 )
#                 print("below", np.mean(offset_btw_rods_below[(pair, i)]) * 1000)

#             for elem in range(self.n_elem):
#                 simulation.connect(
#                     first_rod=self.muscle_rods[pair[0]],
#                     second_rod=self.muscle_rods[pair[1]],
#                     first_connect_idx=elem,
#                     second_connect_idx=elem,
#                 ).using(
#                     SurfaceJointSideBySide,
#                     k=connection_settings.k_val_list[0]
#                     * self.muscle_rods[pair[0]].shear_matrix[2, 2, elem],
#                     nu=connection_settings.nu,
#                     k_repulsive=connection_settings.k_repulsive_val
#                     * self.muscle_rods[pair[0]].shear_matrix[2, 2, elem],
#                     friction_coefficient=connection_settings.friction_coefficient,
#                     velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#                     separation_distance=connection_settings.separation_distance_list[
#                         0
#                     ],
#                     decay_factor=connection_settings.decay_factor_list[0],
#                     rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame[
#                         :, elem
#                     ],
#                     rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame[
#                         :, elem
#                     ],
#                     offset_btw_rods=offset_btw_rods[elem],
#                     rest_rotation_matrix=rest_matrix[:, :, elem],
#                 )
#                 for i in range(connection_settings.connection_range):
#                     if elem > i:
#                         simulation.connect(
#                             first_rod=self.muscle_rods[pair[0]],
#                             second_rod=self.muscle_rods[pair[1]],
#                             first_connect_idx=elem,
#                             second_connect_idx=elem - i - 1,
#                         ).using(
#                             Center2CenterParallelConnection,
#                             k=connection_settings.k_val_list[1]
#                             * self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem - i - 1
#                             ],
#                             nu=connection_settings.nu,
#                             k_repulsive=connection_settings.k_repulsive_val
#                             * self.muscle_rods[pair[0]].shear_matrix[
#                                 2, 2, elem - i - 1
#                             ],
#                             friction_coefficient=connection_settings.friction_coefficient,
#                             velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#                             separation_distance=connection_settings.separation_distance_list[
#                                 1
#                             ],
#                             decay_factor=connection_settings.decay_factor_list[1],
#                             rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame_below[
#                                 (pair, i)
#                             ][
#                                 :, elem - i - 1
#                             ],
#                             rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame_below[
#                                 (pair, i)
#                             ][
#                                 :, elem - i - 1
#                             ],
#                             offset_btw_rods=offset_btw_rods_below[(pair, i)][
#                                 elem - i - 1
#                             ],
#                             rest_rotation_matrix=rest_matrix_below[(pair, i)][
#                                 :, :, elem - i - 1
#                             ],
#                         )
#                     if elem < self.n_elem - 1 - i:
#                         simulation.connect(
#                             first_rod=self.muscle_rods[pair[0]],
#                             second_rod=self.muscle_rods[pair[1]],
#                             first_connect_idx=elem,
#                             second_connect_idx=elem + 1 + i,
#                         ).using(
#                             Center2CenterParallelConnection,
#                             k=connection_settings.k_val_list[1]
#                             * self.muscle_rods[pair[0]].shear_matrix[2, 2, elem],
#                             nu=connection_settings.nu,
#                             k_repulsive=connection_settings.k_repulsive_val
#                             * self.muscle_rods[pair[0]].shear_matrix[2, 2, elem],
#                             friction_coefficient=connection_settings.friction_coefficient,
#                             velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
#                             separation_distance=connection_settings.separation_distance_list[
#                                 1
#                             ],
#                             decay_factor=connection_settings.decay_factor_list[1],
#                             rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame_above[
#                                 (pair, i)
#                             ][
#                                 :, elem
#                             ],
#                             rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame_above[
#                                 (pair, i)
#                             ][
#                                 :, elem
#                             ],
#                             offset_btw_rods=offset_btw_rods_above[(pair, i)][elem],
#                             rest_rotation_matrix=rest_matrix_above[(pair, i)][
#                                 :, :, elem
#                             ],
#                         )
