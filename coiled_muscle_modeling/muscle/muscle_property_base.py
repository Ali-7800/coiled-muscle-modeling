"""To store muscle geometries and properties from Kinetic Materials Research Group"""

import numpy as np
import sympy as sp
import os
from numba import njit
from svt import (Unit,DerivedUnit,SI,Check,MeasuredDataCollection,MeasuredData)

class DataCurve(MeasuredDataCollection):
    """
    Data curve class.
    for storing 2D collections of data
    """
    def __init__(self, **kwargs: tuple(MeasuredDataCollection,str)) -> None:
        Check.max_length(kwargs.keys(),"keyword arguments",1,"At most one keyword argument should be given")
        if kwargs.keys()==1:
            self.name = kwargs.keys()[0]
            Check.object_class(
                        kwargs[self.name],
                        tuple,
                        "keyword argument",
                        "Every keyword given to Data must be in the form of (MeasuredDataCollection,str), where the string is one of {0}".format(self.valid_data_types())
                    )
            Check.object_class(
                kwargs[self.name][0],
                MeasuredDataCollection,
                "",
                "First tuple element must be an instance of MeasuredDataCollection")
            Check.validity(
                kwargs[self.name][1],
                "Second tuple element",
                self.valid_data_types
            )
            Check.length(kwargs[self.name][0].keys(),"curve",2)
            super().__init__()
            self.append(self.name,kwargs[self.name][0])
            self.type = kwargs[self.name][1]
    
    def append(self,name:str,data_collection:MeasuredDataCollection,type:str):
        self.name = name
        Check.condition(hasattr(self,"type"),ValueError,"DataCurve already has a curve")
        Check.object_class(name,str,"name")
        Check.object_class(
            data_collection,
            MeasuredDataCollection,
            "data_collection")
        Check.validity(
            type,
            "type",
            self.valid_data_types
        )
        Check.length(data_collection.keys(),"data_collection",2)
        super().__init__()
        self.append(name,data_collection)
        self.type = type
    
    @staticmethod
    def valid_data_types():
        return ["Simulation","Experiment"]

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
            density_unit = DerivedUnit([SI.kilogram()],3*[SI.meter()],default_power=3),
            youngs_modulus = 1925,  # MPa at 25 degrees
            youngs_modulus_unit = SI.pascal().with_prefix("M"),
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
        
    class CurveCollection:
        """
        Hierarchical muscle curve collection class.
        This is for storing experimental and simulated curve collections for later plotting
        """
        def __init__(
            self,
            **kwargs:DataCurve
            ) -> None:
            self.experiment_curves = {}
            self.simulation_curves = {}
            self.displacement_force_curves = {}
            self.temperature_length_curves = {}
            for curve_key in kwargs.keys():
                Check.object_class(kwargs[curve_key],DataCurve,"given data curve")
                self.append(kwargs[curve_key])
            
            self.equivalent_curves = {"Displacement-Force":[("Displacement","Force"),("Strain","Force"),("Strain","Stress")],"Temperature-Length":{("Temperature","Strain"),("Temperature","Displacement")}}
        
        def append(self,data_collection:DataCurve,classification:str):
            Check.object_class(data_collection,DataCurve,"given data curve")
            Check.object_class(classification,"curve classification",self.equivalent_curves.keys())
            if data_collection.type == "Simulation":
                self.simulation_curves.add(data_collection)
            elif data_collection.type == "Experiment":
                self.experiment_curves.add(data_collection)
            
            if classification == "Displacement-Force":
                self.displacement_force_curves.add(data_collection)
            elif classification == "Temperature-Length":
                self.temperature_length_curves.add(data_collection)
        
        def add_curve_from_file(self,file_path:str,curve_name:str,curve_type:str,x_axis_unit:Unit,y_axis_unit:Unit):
            Check.condition(file_path.endswith(".txt"),ValueError,"data must be stored in a txt file")
            Check.condition(curve_type,"curve type",DataCurve.valid_data_types())
            data = np.loadtxt(file_path)
            Check.condition(data.shape[-1]==2,ValueError,"Data file must contain only two data columns")
            classification = self.classify_curve(x_axis_unit,y_axis_unit)
            measured_data_collection = MeasuredDataCollection()
            measured_data_collection.append("x",MeasuredData(data[:, 0],x_axis_unit))
            measured_data_collection.append("y",MeasuredData(data[:, 1],y_axis_unit))
            curve = DataCurve()
            curve.append(curve_name,measured_data_collection,curve_type,classification)
            self.append(measured_data_collection)
        
        def append_curves_from_folder(self,folder_path:str,curves_name:str,curves_type:str,x_axis_unit:Unit,y_axis_unit:Unit):
            Check.condition(curves_type,"curves type",DataCurve.valid_data_types())
            for i,file in enumerate(os.listdir(folder_path)):
                file_path = os.path.join(folder_path, file)
                Check.condition(file_path.endswith(".txt"),ValueError,"All data in folder must be stored in txt files")
                data = np.loadtxt(file_path)
                Check.condition(data.shape[-1]==2,ValueError,"Data file must contain only two data columns")
                classification = self.classify_curve(x_axis_unit,y_axis_unit)
                measured_data_collection = MeasuredDataCollection()
                measured_data_collection.append("x",MeasuredData(data[:, 0],x_axis_unit))
                measured_data_collection.append("y",MeasuredData(data[:, 1],y_axis_unit))
                curve = DataCurve()
                curve.append(curves_name+"_{0}".format(i),measured_data_collection,curves_type,classification)
                self.append(measured_data_collection)
        
        def plot_curves(
            self,
            curve_type:str,
            x_axis_unit:Unit
            ,y_axis_unit:Unit,
            ):
            Check.condition(curve_type,"curve type",DataCurve.valid_data_types())
            x_label,y_label,classification = self.classify_curve(x_axis_unit,y_axis_unit) 
            if curve_type == "Simulation":
                type_set = self.simulation_curves
            elif curve_type == "Experiment":
                type_set = self.experiment_curves
            
            if classification == "Displacement-Force":
                class_set = self.displacement_force_curves
            elif classification == "Temperature-Length":
                class_set = self.temperature_length_curves
            
            plotting_set = type_set & class_set
            for data_collection in plotting_set:
                x_key = data_collection.keys()[0]
                y_key = data_collection.keys()[1]
                x = getattr(data_collection,x_key)
                y = getattr(data_collection,y_key)
                self.class_conversion(x_key,x_label,x)
                self.class_conversion(y_key,y_label,y)
                data_collection.plot2D(x_key,y_key)
        
        def class_conversion(self,label:str,target_label:str,data:MeasuredData):
            if (label == "Displacement") and (target_label == "Strain"):
                #divide data by initial length
                pass
            elif (label == "Strain") and (target_label == "Displacement"):
                #multiply  data by initial length
                pass 
            elif (label == "Force") and (target_label == "Stress"):
                #divide data by muscle cross sectional area
                pass
            elif (target_label == "Force") and (label == "Stress"):
                #multiply data by muscle cross sectional area
                pass
        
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
        def strain():
            return DerivedUnit([SI.meter()],[SI.meter()])
        
        @staticmethod
        def MPa():
            return SI.pascal().with_prefix("M")
        
        @staticmethod
        def mm():
            return SI.meter().with_prefix("mm")
        
        @staticmethod
        def meter_2():
            return DerivedUnit(2*[SI.meter()])
        
        @staticmethod
        def mm_2():
            return DerivedUnit(2*[SI.meter().with_prefix("mm")])
