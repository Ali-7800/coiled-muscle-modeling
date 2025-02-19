from elastica import *
import numpy as np
from elastica.experimental.connection_contact_joint.parallel_connection import (
    get_connection_vector_straight_straight_rod,
)

from coiled_muscle_modeling.muscle.connect_straight_rods import (
    ContactSurfaceJoint,
    Surface2SurfaceParallelConnection,
    Center2CenterParallelConnection,
    get_connection_vector_straight_straight_rod_with_rest_matrix,
)

def connect_muscle_rods(self, simulation, connection_settings):
    """Apply connection model between muscle fibers in muscle in simulation.

    Parameters
    ----------
    simulation :
        Elastica Simulation
    Returns
    -------

    """
    if len(self.rod_ids) > 1:
        rod_id_pairs = [
            (a, b)
            for idx, a in enumerate(self.rod_ids)
            for b in self.rod_ids[idx + 1 :]
        ]

        # Connect the three fibers in each supercoil
        rod_one_direction_vec_in_material_frame_above = {}
        rod_one_direction_vec_in_material_frame_below = {}
        rod_two_direction_vec_in_material_frame_above = {}
        rod_two_direction_vec_in_material_frame_below = {}
        offset_btw_rods_above = {}
        offset_btw_rods_below = {}
        rest_matrix_above = {}
        rest_matrix_below = {}

        for pair in rod_id_pairs:
            (
                rod_one_direction_vec_in_material_frame,
                rod_two_direction_vec_in_material_frame,
                offset_btw_rods,
                rest_matrix,
            ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
                self.muscle_rods[pair[0]],
                self.muscle_rods[pair[1]],
                (0, self.n_elem),
                (0, self.n_elem),
            )
            print("parallel",np.mean(offset_btw_rods)*1000)
            for i in range(connection_settings.connection_range):
                (
                    rod_one_direction_vec_in_material_frame_above[(pair, i)],
                    rod_two_direction_vec_in_material_frame_above[(pair, i)],
                    offset_btw_rods_above[(pair, i)],
                    rest_matrix_above[(pair, i)],
                ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
                    self.muscle_rods[pair[0]],
                    self.muscle_rods[pair[1]],
                    (0, self.n_elem - 1 - i),
                    (1 + i, self.n_elem),
                )
                print("above",np.mean(offset_btw_rods_above[(pair, i)])*1000)
                (
                    rod_one_direction_vec_in_material_frame_below[(pair, i)],
                    rod_two_direction_vec_in_material_frame_below[(pair, i)],
                    offset_btw_rods_below[(pair, i)],
                    rest_matrix_below[(pair, i)],
                ) = get_connection_vector_straight_straight_rod_with_rest_matrix(
                    self.muscle_rods[pair[0]],
                    self.muscle_rods[pair[1]],
                    (1 + i, self.n_elem),
                    (0, self.n_elem - 1 - i),
                )
                print("below",np.mean(offset_btw_rods_below[(pair, i)])*1000)

            for elem in range(self.n_elem):
                simulation.connect(
                    first_rod=self.muscle_rods[pair[0]],
                    second_rod=self.muscle_rods[pair[1]],
                    first_connect_idx=elem,
                    second_connect_idx=elem,
                ).using(
                    Surface2SurfaceParallelConnection,
                    k=connection_settings.k_val_list[0]* self.muscle_rods[pair[0]].shear_matrix[
                                2, 2, elem
                            ],
                    nu=connection_settings.nu,
                    k_repulsive=connection_settings.k_repulsive_val* self.muscle_rods[pair[0]].shear_matrix[
                                2, 2, elem
                            ],
                    friction_coefficient=connection_settings.friction_coefficient,
                    velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
                    separation_distance = connection_settings.separation_distance_list[0],
                    decay_factor = connection_settings.decay_factor_list[0],
                    rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame[
                        :, elem
                    ],
                    rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame[
                        :, elem
                    ],
                    offset_btw_rods=offset_btw_rods[elem],
                    rest_rotation_matrix=rest_matrix[:, :, elem],
                )
                for i in range(connection_settings.connection_range):
                    if elem > i:
                        simulation.connect(
                            first_rod=self.muscle_rods[pair[0]],
                            second_rod=self.muscle_rods[pair[1]],
                            first_connect_idx=elem,
                            second_connect_idx=elem - i - 1,
                        ).using(
                            Center2CenterParallelConnection,
                            k=connection_settings.k_val_list[1]* self.muscle_rods[pair[0]].shear_matrix[
                                2, 2, elem - i - 1
                            ],
                            nu=connection_settings.nu,
                            k_repulsive=connection_settings.k_repulsive_val
                            * self.muscle_rods[pair[0]].shear_matrix[
                                2, 2, elem - i - 1
                            ],
                            friction_coefficient=connection_settings.friction_coefficient,
                            velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
                            separation_distance = connection_settings.separation_distance_list[1],
                            decay_factor = connection_settings.decay_factor_list[1],
                            rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame_below[
                                (pair, i)
                            ][
                                :, elem - i - 1
                            ],
                            rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame_below[
                                (pair, i)
                            ][
                                :, elem - i - 1
                            ],
                            offset_btw_rods=offset_btw_rods_below[(pair, i)][elem - i - 1],
                            rest_rotation_matrix=rest_matrix_below[(pair, i)][
                                :, :, elem - i - 1
                            ],
                        )
                    if elem < self.n_elem - 1 - i:
                        simulation.connect(
                            first_rod=self.muscle_rods[pair[0]],
                            second_rod=self.muscle_rods[pair[1]],
                            first_connect_idx=elem,
                            second_connect_idx=elem + 1 + i,
                        ).using(
                            Center2CenterParallelConnection,
                            k=connection_settings.k_val_list[1]* self.muscle_rods[pair[0]].shear_matrix[
                                2, 2, elem
                            ],
                            nu=connection_settings.nu,
                            k_repulsive=connection_settings.k_repulsive_val* self.muscle_rods[pair[0]].shear_matrix[
                                2, 2, elem
                            ],
                            friction_coefficient=connection_settings.friction_coefficient,
                            velocity_damping_coefficient=connection_settings.velocity_damping_coefficient,
                            separation_distance = connection_settings.separation_distance_list[1],
                            decay_factor = connection_settings.decay_factor_list[1],
                            rod_one_direction_vec_in_material_frame=rod_one_direction_vec_in_material_frame_above[
                                (pair, i)
                            ][
                                :, elem
                            ],
                            rod_two_direction_vec_in_material_frame=rod_two_direction_vec_in_material_frame_above[
                                (pair, i)
                            ][:, elem],
                            offset_btw_rods=offset_btw_rods_above[(pair, i)][elem],
                            rest_rotation_matrix=rest_matrix_above[(pair, i)][
                                :, :, elem
                            ],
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
