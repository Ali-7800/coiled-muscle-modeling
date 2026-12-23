from elastica import *
import numpy as np
from collections import defaultdict
from coiled_muscle_modeling.muscle.fiber_init import (
    get_fiber_geometry,
)
from coiled_muscle_modeling.muscle.callback import (
    MuscleRodCallBack,
    AnalysisDict,
)

from coiled_muscle_modeling.muscle.property_base import (HierarchicalMuscleBase)
from coiled_muscle_modeling.muscle.forcing import PointSpring


class CoiledMuscle:
    """
    This class initilizes a coiled muscle out of a collection of coiled cosserat rods.

    Attributes
    ----------


    """

    def __init__(
        self,
        muscle_base:HierarchicalMuscleBase
    ):

        """

        Parameters
        ----------
        muscle_base: HierarchicalMuscleBase
            class containing muscle defining properties properties.

        """
        self.muscle_sim_settings = muscle_base.sim_settings
        self.muscle_properties = muscle_base.properties
        self.muscle_geometry = muscle_base.geometry
        self.muscle_connection_model = muscle_base.connection_model
        self.muscle_self_contact_model = muscle_base.self_contact_model
        self.unit_collection = muscle_base.unit_collection
        self.n_turns = (
            self.muscle_geometry.turns_per_length_list[0] * self.muscle_geometry.muscle_length
        )
        self.n_elem = int(self.muscle_sim_settings.n_elem_per_coil * self.n_turns)
        # print(self.n_elem)
        self.muscle_rods = {}
        self.muscle_rods_start_actuation_properties = {}

        self.rod_ids = [
            ("rod_id", l) for l in range(self.muscle_geometry.n_ply_per_coil_level[0])
        ]
        self.n_coil_levels = len(self.muscle_geometry.n_ply_per_coil_level)

        # create unique rod ids for each fiber
        i = 1
        while i < self.n_coil_levels:
            self.rod_ids = [
                (*a, b)
                for a in self.rod_ids
                for b in range(self.muscle_geometry.n_ply_per_coil_level[i])
            ]
            i += 1

        for rod_id in self.rod_ids:
            fiber_offset_list = np.zeros((self.n_coil_levels,))
            fiber_offset_list[0] = self.muscle_geometry.angular_offset
            for coil_level in range(1, self.n_coil_levels):
                fiber_offset_list[coil_level] = (
                    2
                    * np.pi
                    * rod_id[coil_level + 1]
                    / self.muscle_geometry.n_ply_per_coil_level[coil_level]
                )
            # initialize start actuation properties
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_kappa")
            ] = np.zeros((3, self.n_elem - 1))
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_sigma")
            ] = np.zeros((3, self.n_elem))
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_bend_matrix")
            ] = np.zeros((3, 3, self.n_elem - 1))
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_shear_matrix")
            ] = np.zeros((3, 3, self.n_elem))
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_mass_second_moment_of_inertia")
            ] = np.zeros((3, 3, self.n_elem))
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_inv_mass_second_moment_of_inertia")
            ] = np.zeros((3, 3, self.n_elem))

            # get element positions and directors of each fiber
            (
                fiber_length,
                fiber_start,
                fiber_position_collection,
                fiber_director_collection,
                intrinsic_link,
                injected_twist,
            ) = get_fiber_geometry(
                n_elem=self.n_elem,
                radial_profile_list=self.muscle_geometry.radial_profile_list,
                start_position=self.muscle_geometry.start_position,
                direction=self.muscle_geometry.direction,
                normal=self.muscle_geometry.normal,
                offset_list=fiber_offset_list,
                length=self.muscle_geometry.muscle_length,
                turns_per_length_list=self.muscle_geometry.turns_per_length_list,
                initial_link_per_fiber_length=self.muscle_geometry.initial_link_per_fiber_length,
                CCW_list=self.muscle_geometry.CCW_list,
                check_twist_difference=True,
                position_noise_scale=self.muscle_sim_settings.position_noise_scale,
            )

            # intialize constrain properties
            self.muscle_rods_start_actuation_properties[
                (rod_id, "constrain_start_positions")
            ] = np.zeros_like(fiber_position_collection)
            self.muscle_rods_start_actuation_properties[
                (rod_id, "constrain_start_directors")
            ] = np.zeros_like(fiber_director_collection)

            np.random.seed(0)
            fiber_radius = self.muscle_geometry.fiber_radius * np.ones(
                self.n_elem
            ) + self.muscle_sim_settings.radial_noise_scale * np.random.uniform(
                -1.0, 1.0, self.n_elem
            )

            # construct muscle fiber
            self.muscle_rods[rod_id] = CosseratRod.straight_rod(
                self.n_elem,
                fiber_start,
                self.muscle_geometry.direction,
                self.muscle_geometry.normal,
                fiber_length,
                fiber_radius,
                self.muscle_properties.density,
                youngs_modulus=self.muscle_properties.youngs_modulus/self.muscle_sim_settings.E_scale,
                shear_modulus=self.muscle_properties.shear_modulus/self.muscle_sim_settings.E_scale,
                position=fiber_position_collection,
                directors=fiber_director_collection,
            )
            self.muscle_rods[
                rod_id
            ].velocity_collection += self.muscle_sim_settings.velocity_noise_scale * np.random.uniform(
                -1.0, 1.0, fiber_position_collection.shape
            )

    def append_muscle_to_sim(self, simulation):
        """Appends muscle rods to a simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.append(self.muscle_rods[rod_id])

    def dampen_muscle(self, simulation, *args, **kwargs):
        """Adds damping to muscle rods in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.dampen(self.muscle_rods[rod_id]).using(
                *args,
                **kwargs,
            )

    def fix_shape_and_store_start_properties(self):
        """Fixes the shape of the muscle rods in simulation and stores start actuation properties after finalizing the sim.


        Parameters
        ----------

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            # store start actuation properties
            self.muscle_rods_start_actuation_properties[(rod_id, "start_kappa")][
                :
            ] = self.muscle_rods[rod_id].kappa[:]
            self.muscle_rods_start_actuation_properties[(rod_id, "start_sigma")][
                :
            ] = self.muscle_rods[rod_id].sigma[:]
            self.muscle_rods_start_actuation_properties[(rod_id, "start_shear_matrix")][
                :
            ] = self.muscle_rods[rod_id].shear_matrix[:]
            self.muscle_rods_start_actuation_properties[(rod_id, "start_bend_matrix")][
                :
            ] = self.muscle_rods[rod_id].bend_matrix[:]
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_mass_second_moment_of_inertia")
            ][:] = self.muscle_rods[rod_id].mass_second_moment_of_inertia[:]
            self.muscle_rods_start_actuation_properties[
                (rod_id, "start_inv_mass_second_moment_of_inertia")
            ][:] = self.muscle_rods[rod_id].inv_mass_second_moment_of_inertia[:]
            self.muscle_rods_start_actuation_properties[
                (rod_id, "constrain_start_positions")
            ][:] = self.muscle_rods[rod_id].position_collection[:]
            self.muscle_rods_start_actuation_properties[
                (rod_id, "constrain_start_directors")
            ][:] = self.muscle_rods[rod_id].director_collection[:]

            # fix muscle shape
            self.muscle_rods[rod_id].rest_kappa[:] = self.muscle_rods[rod_id].kappa[:]
            self.muscle_rods[rod_id].rest_sigma[:] = self.muscle_rods[rod_id].sigma[:]
            # self.muscle_rods[rod_id].shear_matrix[2,2,:] *= 7e1

    def muscle_callback(self, simulation, analysis_dict_list,rendering_dict_list, step_skip):
        """Adds callback to muscle rods in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        analysis_dict_list: List
            list to store callback dictionary for each fiber
        rendering_dict_list: List
            list to store callback dictionary for each fiber

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            rendering_dict_list.append(
                defaultdict(list)
            )  # list which collected data will be append
            analysis_dict_list.append(
                AnalysisDict(self.unit_collection)
            )  # list which collected data will be append
            
            # set the diagnostics for rod and collect data
            simulation.collect_diagnostics(self.muscle_rods[rod_id]).using(
                MuscleRodCallBack,
                step_skip=step_skip,
                analysis_dict= analysis_dict_list[len(analysis_dict_list) - 1],
                rendering_dict= rendering_dict_list[len(rendering_dict_list) - 1],
            )

    def add_forcing_to_muscle(self, simulation, *args, **kwargs):
        """Adds forcing to muscle rods in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        args:
            forcing arguments
        kwargs:
            forcing keyword arguments

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.add_forcing_to(self.muscle_rods[rod_id]).using(*args, **kwargs)

    def connect_muscle_to_point(self, simulation, nu, point, index, *args, **kwargs):
        """connect muscle rods to a point in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        nu:
            Damping constant
        point:
            point to connect the muscle to
        index:
            node index where rods connect
        args:
            forcing arguments
        kwargs:
            forcing keyword arguments

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.add_forcing_to(self.muscle_rods[rod_id]).using(
                PointSpring,
                k=self.muscle_rods[rod_id].shear_matrix[2, 2, -1] * 10,
                nu=nu,
                point=point,
                index=index,
                *args,
                **kwargs,
            )

    def connect_to(
        self,
        simulation,
        system,
        joint,
        first_connect_idx,
        second_connect_idx,
        *args,
        **kwargs,
    ):
        """Adds connection between muscle rods and external system in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        system:
            rod-like object
        first_connect_idx:
            first connection idx
        second_connect_idx:
            second connection idx
        args:
            connection arguments
        kwargs:
            connection keyword arguments

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.connect(
                first_rod=self.muscle_rods[rod_id],
                second_rod=system,
                first_connect_idx=first_connect_idx,
                second_connect_idx=second_connect_idx,
            ).using(joint, *args, **kwargs)
    
    def detect_contact_with(
        self,
        simulation,
        system,
        contact_class,
        *args,
        **kwargs,
    ):
        """Adds connection between muscle rods and external system in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        system:
            rod-like object
        first_connect_idx:
            first connection idx
        second_connect_idx:
            second connection idx
        args:
            connection arguments
        kwargs:
            connection keyword arguments

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.detect_contact_between(
                first_system=self.muscle_rods[rod_id],
                second_system=system,
            ).using(contact_class, *args, **kwargs)

    def constrain_muscle(self, simulation, *args, **kwargs):
        """Adds constraint to muscle rods in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        args:
            constrain arguments
        kwargs:
            constrain keyword arguments

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.constrain(self.muscle_rods[rod_id]).using(
                *args,
                constrain_start_positions=self.muscle_rods_start_actuation_properties[
                    (rod_id, "constrain_start_positions")
                ],
                constrain_start_directors=self.muscle_rods_start_actuation_properties[
                    (rod_id, "constrain_start_directors")
                ],
                **kwargs,
            )

    def actuate(self, simulation, *args, **kwargs):
        """Adds forcing to muscle rods in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        args:
            actuation arguments
        kwargs:
            actuation keyword arguments

        Returns
        -------

        """
        for rod_id in self.rod_ids:
            simulation.add_forcing_to(self.muscle_rods[rod_id]).using(
                *args,
                start_density=self.muscle_properties.density,
                start_radius=self.muscle_geometry.fiber_radius,
                start_kappa=self.muscle_rods_start_actuation_properties[
                    (rod_id, "start_kappa")
                ],
                start_sigma=self.muscle_rods_start_actuation_properties[
                    (rod_id, "start_sigma")
                ],
                start_bend_matrix=self.muscle_rods_start_actuation_properties[
                    (rod_id, "start_bend_matrix")
                ],
                start_shear_matrix=self.muscle_rods_start_actuation_properties[
                    (rod_id, "start_shear_matrix")
                ],
                start_mass_second_moment_of_inertia=self.muscle_rods_start_actuation_properties[
                    (rod_id, "start_mass_second_moment_of_inertia")
                ],
                start_inv_mass_second_moment_of_inertia=self.muscle_rods_start_actuation_properties[
                    (rod_id, "start_inv_mass_second_moment_of_inertia")
                ],
                **kwargs,
            )

    def apply_self_contact(self, simulation):
        """Apply self contact to muscle rods in simulation.


        Parameters
        ----------
        simulation :
            Elastica Simulation
        Returns
        -------

        """
        rod_id_pairs = self.muscle_self_contact_model.pair_rod_ids(self.rod_ids)
        self.muscle_self_contact_model.connect_rods(simulation,rod_id_pairs,self.muscle_rods,self.n_elem)
    

    def connect_muscle_rods(self, simulation):
        """Apply connection model between muscle fibers in muscle in simulation.

        Parameters
        ----------
        simulation :
            Elastica Simulation
        Returns
        -------

        """

        rod_id_pairs = self.muscle_connection_model.pair_rod_ids(self.rod_ids)
        self.muscle_connection_model.connect_rods(simulation,rod_id_pairs,self.muscle_rods,self.n_elem)
    
        
            