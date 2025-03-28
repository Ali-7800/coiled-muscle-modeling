"""To store muscle geometries and properties from Kinetic Materials Research Group"""

import numpy as np
import sympy as sp
import os
from numba import njit
from svt import (Unit,SI,Check,Measured)

class HierarchicalMuscleBase:
    """
    Base hierarchical muscle properties class.
    All muscles in library should be derived from this one.
    """
    def __init__(self) -> None:
        self.sim_settings = None
        self.geometry = None,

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
            turns_per_length:float,
            CCW:bool,
            n_ply_per_coil:int,
            additional_link_per_fiber_length:float):
        """
        This method increases the muscle hierarchy level by 1 (As in coils the muscle an extra time)
        Examples: 
        if class is a monocoiled muscle it converts class into a supercoiled class
        if class is a supercoiled muscle it converts class into a hypercoiled class
        """
        self.geometry.radial_profile_list.insert(0,radial_profile)
        self.geometry.turns_per_length_list.insert(0,turns_per_length)
        self.geometry.CCW_list.insert(0,CCW)
        self.geometry.n_ply_per_coil_level.insert(0,n_ply_per_coil)
        self.geometry.initial_link_per_fiber_length += additional_link_per_fiber_length

    class Geometry:
        """
        Hierarchical muscle geometry class.
        """
        def __init__(
            self,
            fiber_radius:float,
            radial_profile_list:list,
            start_position:np.ndarray,
            direction:np.ndarray,
            normal:np.ndarray,
            angular_offset:float,
            muscle_length:float,
            turns_per_length_list:list,
            initial_link_per_fiber_length:float,
            CCW_list:list,
            n_ply_per_coil_level:list,) -> None:
            self.fiber_radius = fiber_radius
            self.radial_profile_list = radial_profile_list
            for profile in self.radial_profile_list:
                Check.condition(callable(profile),ValueError,"Every radial profile must be callable")
            self.start_position = start_position
            self.direction = direction
            self.normal = normal
            self.angular_offset = angular_offset
            self.muscle_length = muscle_length
            self.turns_per_length_list = turns_per_length_list
            for turns_per_length in self.turns_per_length_list:
                Check.condition(
                    isinstance(turns_per_length, (int,float)) and (turns_per_length>0),
                    ValueError,
                    "Every number of turns per length value should be a positive real number")
            self.initial_link_per_fiber_length = initial_link_per_fiber_length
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

        def compute_number_of_rods(self):
            n_rods = 1
            for n_ply_per_coil in self.n_ply_per_coil_level:
                n_rods *= n_ply_per_coil
            return n_rods
        
        def compute_cross_sectional_area(self):
            return self.n_rods*np.pi*(self.fiber_radius**2)
        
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
        def constant_profile(val, s):
            return val

        @staticmethod
        def linear_profile(start_val, slope, s):
            return start_val + (slope * s)

        @staticmethod
        def box_profile(box_to_total_length_ratio, val, s):
            box_length = box_to_total_length_ratio
            non_box_length = (1 - box_to_total_length_ratio) / 2
            box = 1 / (1 + sp.exp(-100 * (s - non_box_length))) - 1 / (
                1 + sp.exp(-100 * (s - box_length - non_box_length))
            )
            return val * box
            

    class SimSettings:
        """
        Hierarchical muscle simulation settings class.
        """
        def __init__(
            self,
            n_elem_per_coil:float,
            nu:float,
            actuation_start_temperature:float,
            actuation_end_temperature:float,
            actuation_coefficient:float,
            actuation_power:float,
            E_scale=1,
            radial_noise_scale = 0,
            position_noise_scale = 0,
            velocity_noise_scale = 0) -> None:
            
            self.n_elem_per_coil = n_elem_per_coil
            self.nu = nu
            self.actuation_start_temperature = actuation_start_temperature
            self.actuation_end_temperature = actuation_end_temperature
            Check.condition(
                actuation_end_temperature>actuation_start_temperature,
                ValueError,
                "Actuation end temperature must be higher than start temperature",
            )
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
            density = 1090,  # kg/m^3
            density_unit = SI.kilogram()/(SI.meter())**3,
            youngs_modulus = 1925,  # MPa at 25 degrees
            youngs_modulus_unit = SI.pascal("M"),
            poisson_ratio = 0.5,
            thermal_expansion_coefficient = 1.44e-4,  # 1/°C 8e-5  8e-5
            friction_coefficient = 5e-1,
            velocity_damping_coefficient = 1e5,
            ) -> None:
            self.density = density
            self.density_unit = density_unit
            Check.object_class(
                    density_unit,
                    Unit,
                    "density_unit"
                )
            self.youngs_modulus = youngs_modulus
            self.youngs_modulus_unit = youngs_modulus_unit
            Check.object_class(
                    youngs_modulus_unit,
                    Unit,
                    "youngs_modulus_unit"
                )
            self.shear_modulus = youngs_modulus/(2 * (1 + poisson_ratio))
            self.thermal_expansion_coefficient = thermal_expansion_coefficient
            self.friction_coefficient = friction_coefficient
            self.velocity_damping_coefficient = velocity_damping_coefficient
        
    class MuscleCurve(Measured.Curve):
        """
        Hierarchical muscle curve collection class.
        This is for storing experimental and simulated curve collections for later plotting
        """
        def __init__(
            self,
            x:Measured,
            y:Measured,
            cross_sectional_area:Measured,
            muscle_length:Measured,
            type:str,
            ) -> None:
            super().__init__(x, y)
            Check.validity(type,"Curve type",self.valid_types())
            self.type = type
            self.muscle_length = muscle_length
            self.cross_sectional_area = cross_sectional_area
            self.x_label,self.y_label,self.classification = self.classify_curve(self.x.unit,self.y.unit)
            self.equivalent_curves = {"Displacement-Force":[("Displacement","Force"),("Strain","Force"),("Strain","Stress")],"Temperature-Length":{("Temperature","Strain"),("Temperature","Displacement")}}
        
        
        def class_conversion(self,label:str,target_label:str,data:Measured):
            if (label == "Displacement") and (target_label == "Strain"):
                #divide data by initial length
                data.scale(1/self.muscle_length)
            elif (label == "Strain") and (target_label == "Displacement"):
                #multiply data by initial length
                data.scale(self.muscle_length)
            elif (label == "Force") and (target_label == "Stress"):
                #divide data by muscle cross sectional area
                data.scale(1/self.cross_sectional_area)
            elif (label == "Stress") and (target_label == "Force"):
                #multiply data by muscle cross sectional area
                data.scale(self.cross_sectional_area)
        
        @staticmethod
        def classify_curve(x_axis_unit,y_axis_unit):
            if x_axis_unit.dimension() == "(length)" and y_axis_unit.dimension() == "(mass*length)/(time*time)":
                x_label = "Displacement"
                y_label = "Force"
                classification = "Displacement-Force"
            elif x_axis_unit.dimension() == "()" and y_axis_unit.dimension() == "(mass*length)/(time*time)":
                x_label = "Strain"
                y_label = "Force"
                classification = "Displacement-Force"
            elif x_axis_unit.dimension() == "()" and y_axis_unit.dimension() == "(mass)/(time*time*length)":
                x_label = "Strain"
                y_label = "Stress"
                classification = "Displacement-Force"
            elif x_axis_unit.dimension() == "(temperature)" and y_axis_unit.dimension() == "()":
                x_label = "Temperature"
                y_label = "Strain"
                classification = "Temperature-Length"
            elif x_axis_unit.dimension() == "(temperature)" and y_axis_unit.dimension() == "(length)":
                x_label = "Temperature"
                y_label = "Displacement"
                classification = "Temperature-Length"
            else:
                ValueError("x axis dimensions and y axis dimensions do not make a known curve type, please check units or add new curve type")
            return x_label,y_label,classification
        
        @staticmethod
        def valid_types():
            return ["Simulation","Experiment"]
        

    
    class Connection:
        """
        Hierarchical muscle rod connection class.
        This is for connecting the muscle rods togther
        """
        def __init__(self) -> None:
            pass
        
        @staticmethod
        def tracation_separation_curve_force(distance,normalized_distance_vector,k,separation_distance,decay_factor):
            spring_force = np.zeros_like(normalized_distance_vector)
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

        @staticmethod
        def hertzian_contact(k_repulsive,penetration_strain,normalized_distance_vector):
            idx_penetrate = np.where(penetration_strain <= 0)[0]
            k_contact = np.zeros(penetration_strain.shape[0])
            k_contact_temp = -k_repulsive * np.abs(penetration_strain) ** (1.5)
            k_contact[idx_penetrate] += k_contact_temp[idx_penetrate]
            contact_force = k_contact * normalized_distance_vector
            return contact_force,idx_penetrate
    
    class MuscleUnits(SI):
        """
        Hierarchical muscle unit class.
        This is for storing commonly used units
        """
        def __init__(self) -> None:
            super().__init__()

        @staticmethod
        def strain_percent():
            return 100*SI.meter()/SI.meter()
        
        @staticmethod
        def MPa():
            return SI.pascal("M")
        
        @staticmethod
        def mm():
            return SI.meter("mm")