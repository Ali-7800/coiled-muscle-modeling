"""To store muscle geometries and properties from Kinetic Materials Research Group"""

import numpy as np
import sympy as sp
from numba import njit
from svt import (Unit,SI,MiscUnits,Check,Measured)
from coiled_muscle_modeling.muscle.interaction_blocks import (
    AdhesionBlock,
    DistanceBlock,
    ContactBlock,
    FrictionBlock,
    TorqueBlock,
)

class HierarchicalMuscleBase:
    """
    Base hierarchical muscle properties class.
    All muscles in library should be derived from this one.
    """
    def __init__(
        self,
        sim_settings,
        geometry,
        properties,
        damping,
        connection_model,
        self_contact_model,
        unit_collection) -> None:
        Check.object_class(sim_settings,HierarchicalMuscleBase.SimSettings,"sim_settings")
        self.sim_settings = sim_settings
        Check.object_class(geometry,HierarchicalMuscleBase.Geometry,"geometry")
        self.geometry = geometry
        Check.object_class(properties,HierarchicalMuscleBase.MaterialProperties,"properties")
        self.properties = properties
        Check.object_class(damping,HierarchicalMuscleBase.Damping,"damping")
        self.damping = damping
        Check.object_class(connection_model,HierarchicalMuscleBase.NoInteractionModel,"connection_model")
        self.connection_model = connection_model
        Check.object_class(self_contact_model,HierarchicalMuscleBase.NoInteractionModel,"self_contact_model")
        self.self_contact_model = self_contact_model
        self.unit_collection = unit_collection

    def reduce(self,lost_link_per_fiber_length:float):
        """
        This method reduces the muscle hierarchy level by 1 (As in uncoils the muscle by one level)
        Examples: 
        if class is a supercoiled muscle it converts class into a ply
        if class is a hypercoiled muscle it converts class into a supercoiled ply
        """
        self.geometry.radial_profile_list = self.geometry.radial_profile_list[1:]
        self.geometry.turns_per_length_list = self.geometry.turns_per_length_list[1:]
        self.geometry.CCW_list = self.geometry.CCW_list[1:]
        self.geometry.n_ply_per_coil_level = self.geometry.n_ply_per_coil_level[1:]
        self.geometry.initial_link_per_fiber_length -= lost_link_per_fiber_length

    def increase(
            self,
            radial_profile:callable,
            turns_per_length:Measured,
            CCW:bool,
            n_ply_per_coil:int,
            additional_link_per_fiber_length:Measured):
        """
        This method increases the muscle hierarchy level by 1 (As in coils the muscle an extra time)
        Examples: 
        if class is a monocoiled muscle it converts class into a supercoiled class
        if class is a supercoiled muscle it converts class into a hypercoiled class
        """
        self.geometry.radial_profile_list.insert(0,radial_profile)
        self.geometry.turns_per_length_list.insert(0,turns_per_length.match_unit_to(self.unit_collection))
        self.geometry.CCW_list.insert(0,CCW)
        self.geometry.n_ply_per_coil_level.insert(0,n_ply_per_coil)
        self.geometry.initial_link_per_fiber_length += additional_link_per_fiber_length.match_unit_to(self.unit_collection)

    class Geometry:
        """
        Hierarchical muscle geometry class.
        """
        def __init__(
            self,
            unit_collection:Unit.Collection,
            fiber_radius:Measured,
            radial_profile_list:list,
            start_position:np.ndarray,
            direction:np.ndarray,
            normal:np.ndarray,
            angular_offset:float,
            muscle_length:Measured,
            turns_per_length_list:list,
            initial_link_per_fiber_length:Measured,
            CCW_list:list,
            n_ply_per_coil_level:list,) -> None:
            
            fiber_radius.match_unit_to(unit_collection)
            self.fiber_radius = fiber_radius.value
            self.measured_fiber_radius = fiber_radius
            self.radial_profile_list = radial_profile_list
            for profile in self.radial_profile_list:
                Check.condition(callable(profile),ValueError,"Every radial profile must be callable")
            self.start_position = start_position
            self.direction = direction
            self.normal = normal
            self.angular_offset = angular_offset
            muscle_length.match_unit_to(unit_collection)
            self.muscle_length = muscle_length.value
            self.turns_per_length_list = turns_per_length_list
            for i,turns_per_length in enumerate(self.turns_per_length_list):
                Check.condition(
                    isinstance(turns_per_length, Measured) and (turns_per_length.value>0),
                    ValueError,
                    "Every number of turns per length value should be a positive real number")
                length_per_turn = 1/turns_per_length
                length_per_turn.match_unit_to(unit_collection)
                self.turns_per_length_list[i] = 1/length_per_turn.value
            length_per_link = 1/initial_link_per_fiber_length
            length_per_link.match_unit_to(unit_collection)
            self.initial_link_per_fiber_length = 1/length_per_link.value
            self.CCW_list = CCW_list
            for ccw in CCW_list:
                Check.object_class(
                    ccw,
                    bool,
                    "CCW"
                )
            self.n_ply_per_coil_level = n_ply_per_coil_level
            for n_ply_per_coil in n_ply_per_coil_level:
                Check.condition(
                    isinstance(n_ply_per_coil, int) and (n_ply_per_coil>0),
                    ValueError,
                    "Every number of plys per coil value should be a positive integer"
                )

            self.n_rods = self.compute_number_of_rods()
            self.cross_sectional_area = self.compute_cross_sectional_area()
            self.second_moment_of_inertia = self.compute_second_moment_of_inertia()

        def compute_number_of_rods(self):
            n_rods = 1
            for n_ply_per_coil in self.n_ply_per_coil_level:
                n_rods *= n_ply_per_coil
            return n_rods
        
        def compute_cross_sectional_area(self):
            return self.n_rods*np.pi*(self.measured_fiber_radius**2)
        
        def compute_second_moment_of_inertia(self):
            A0 = np.pi * (self.measured_fiber_radius**2)
            return A0**2 / (4.0 * np.pi)
        
        @staticmethod
        @njit(cache=True)
        def helix_arclength(k, r, helix_length):
            return helix_length * np.sqrt((2 * np.pi * r * k) ** 2 + 1)

        @staticmethod
        @njit(cache=True)
        def helix_length_per_coil(k, r):
            return np.sqrt((2 * np.pi * r * k) ** 2 + 1) / k

        @staticmethod
        @njit(cache=True)
        def conical_helix_length(start_radius, cone_slope, height, n_turns_per_length):
            k = 2 * np.pi * n_turns_per_length
            m = cone_slope
            end_radius = start_radius + m * height
            a = k * start_radius / np.sqrt((m ** 2) + 1)
            b = k * end_radius / np.sqrt((m ** 2) + 1)
            length_at_a = (a * np.sqrt(a ** 2 + 1) + np.arcsinh(a)) / 2
            length_at_b = (b * np.sqrt(b ** 2 + 1) + np.arcsinh(b)) / 2
            length = (m ** 2 + 1) * (length_at_b - length_at_a) / (m * k)
            return length
        
        @staticmethod
        def constant_profile(val:Measured,s,unit_collection:Unit.Collection):
            val.match_unit_to(unit_collection)
            return val.value

        @staticmethod
        def linear_profile(start_val:Measured,slope:Measured, s,unit_collection:Unit.Collection):
            start_val.match_unit_to(unit_collection)
            slope.match_unit_to(unit_collection)
            return (start_val.value + (slope.value * s))

        @staticmethod
        def box_profile(box_to_total_length_ratio:float,val:Measured,s,unit_collection:Unit.Collection):
            Check.condition(box_to_total_length_ratio<1 and box_to_total_length_ratio>0,ValueError,"box_to_total_length_ratio must be between 0 and 1")
            box_length = box_to_total_length_ratio
            non_box_length = (1 - box_to_total_length_ratio) / 2
            box = 1 / (1 + sp.exp(-100 * (s - non_box_length))) - 1 / (
                1 + sp.exp(-100 * (s - box_length - non_box_length))
            )
            val.match_unit_to(unit_collection)
            return (val.value * box)
    
    class Damping:
        def __init__(self,
                    nu:float,
                    laplace_filter= False,
                    laplace_filter_order= 7,) -> None:
            self.nu = nu
            self.laplace_filter = laplace_filter
            self.laplace_filter_order = laplace_filter_order

    class SimSettings:
        """
        Hierarchical muscle simulation settings class.
        """
        def __init__(
            self,
            unit_collection:Unit.Collection,
            n_elem_per_coil:float,
            actuation_start_temperature:Measured,
            actuation_end_temperature:Measured,
            actuation_coefficient:float,
            actuation_power:float,
            E_scale=1,
            radial_noise_scale = 0,
            position_noise_scale = 0,
            velocity_noise_scale = 0) -> None:
            
            self.n_elem_per_coil = n_elem_per_coil
            Check.condition(
                actuation_end_temperature>actuation_start_temperature,
                ValueError,
                "Actuation end temperature must be higher than start temperature",
            )
            actuation_start_temperature.match_unit_to(unit_collection)
            self.actuation_start_temperature = actuation_start_temperature.value
            actuation_end_temperature.match_unit_to(unit_collection)
            self.actuation_end_temperature = actuation_end_temperature.value
            self.actuation_coefficient = actuation_coefficient
            self.actuation_power = actuation_power
            Check.condition(
                (actuation_coefficient>0) and (n_elem_per_coil>0),
                ValueError,
                "Actuation coefficient, actuation power and number of elements per coil must be positive"
            )
            self.E_scale = E_scale
            self.radial_noise_scale = radial_noise_scale
            self.position_noise_scale = position_noise_scale
            self.velocity_noise_scale  = velocity_noise_scale 

    class MaterialProperties:
        """
        Hierarchical muscle material properties class.
        Default material is Nylon 6/6
        """
        def __init__(
            self,
            unit_collection:Unit.Collection,
            density:Measured = Measured(1090,SI.Kg()/(SI.m())**3),  # kg/m^3
            youngs_modulus:Measured = Measured(1925,SI.Pa("M")),  # MPa at 25 degrees
            poisson_ratio:float = 0.5,
            thermal_expansion_coefficient = Measured(1.44e-4,MiscUnits.per_celsius()),  # 1/°C 8e-5  8e-5
            friction_coefficient = 5e-1,
            velocity_damping_coefficient = 1e5,
            ) -> None:
            density.match_unit_to(unit_collection)
            self.density = density.value
            youngs_modulus.match_unit_to(unit_collection)
            self.youngs_modulus = youngs_modulus.value
            self.shear_modulus = self.youngs_modulus/(2 * (1 + poisson_ratio))
            thermal_expansion_coefficient.match_unit_to(unit_collection)
            self.thermal_expansion_coefficient = thermal_expansion_coefficient.value
            self.friction_coefficient = friction_coefficient
            self.velocity_damping_coefficient = velocity_damping_coefficient

    class NoInteractionModel:
        """
        Hierarchical muscle rod interaction model class.
        This is for defining interactions between muscle fibers, by default it does nothing
        """
        def __init__(self) -> None:
            pass

        def connect_rods(self,simulation,rod_id_pairs,muscle_rods,n_elem):
            pass
        
        @staticmethod
        def pair_rod_ids(rod_ids):
            rod_id_pairs = [
                (a, b)
                for idx, a in enumerate(rod_ids)
                for b in rod_ids[idx + 1 :]
            ]
            return rod_id_pairs
        
    
