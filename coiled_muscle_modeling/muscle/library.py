"""To store muscle data from Kinetic Materials Research Group using HierarchicalMuscleBase"""

import numpy as np
import os
from coiled_muscle_modeling.muscle.muscle_property_base import HierarchicalMuscleBase
from svt import Unit,Measured,SI,MiscUnits
from coiled_muscle_modeling.muscle.muscle_units import MuscleUnits


class SamuelMonocoil(HierarchicalMuscleBase):
    def __init__(self,
                 unit_collection:Unit.Collection,
                 coil_radius_modifier:float,
                 fiber_radius_modifier:float,
                 muscle_length:float,
                 experimental_data=False) -> None:

        actuation_power = 0.85
        sim_settings = HierarchicalMuscleBase.SimSettings(
            n_elem_per_coil= 12,
            nu= 3e-3,
            actuation_start_temperature= Measured(25,MiscUnits.celsius()),  # °C
            actuation_end_temperature= Measured(150,MiscUnits.celsius()),  # °C
            actuation_coefficient= 0.061
            * ((38.89 - 25) ** (1 - actuation_power))
            / 100,  # 0.025,0.064*  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_power= actuation_power,
            E_scale= 1e6,
        ) 

        # data from Kinetic Research Group
        coils_per_length = Measured(0.55,1/MuscleUnits.mm())  # illustrator method #10e3 / 16
        fiber_diameter = fiber_radius_modifier*Measured(0.8,MuscleUnits.mm())  # 0.8e-3 #0.95 active 1.05 passive
        external_coil_diameter = Measured(2.43,MuscleUnits.mm())  # illustrator method
        coil_radius =  coil_radius_modifier*(external_coil_diameter - fiber_diameter) / 2  #1.05 active 0.95 passive
        def coil_profile(s):
            return HierarchicalMuscleBase.Geometry.box_profile(box_to_total_length_ratio=0.95, val=coil_radius, s=s / muscle_length,unit_collection)

        initial_link_per_fiber_length = Measured(0.366,1/MuscleUnits.mm())  # turns/meter = 366
        geometry = HierarchicalMuscleBase.Geometry(
            unit_collection,
            fiber_radius = fiber_diameter / 2, 
            radial_profile_list = [coil_profile],
            start_position = np.array([0.0, 0.0, 0.0]),
            direction = np.array([0.0, 0.0, 1.0]),
            normal = np.array([1.0, 0.0, 0.0]),
            angular_offset =  0,  # rad
            muscle_length = muscle_length,
            turns_per_length_list = [coils_per_length],
            initial_link_per_fiber_length = initial_link_per_fiber_length, 
            CCW_list = [False],
            n_ply_per_coil_level= [1],
        )
        properties = HierarchicalMuscleBase.MaterialProperties()
        connection = HierarchicalMuscleBase.Interaction()
        contact = HierarchicalMuscleBase.Interaction()
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        connection,
        contact,
        )
        self.name = "Samuel_monocoil"

        if experimental_data == True:
            self.passive_list = []
            for file in os.listdir("ExperimentalData/SamuelMuscles/Monocoil/Passive"):
                if file.endswith(".txt"):
                    current_curve = np.loadtxt(os.path.join("ExperimentalData/SamuelMuscles/Monocoil/Passive", file))
                    self.passive_list.append(self.MuscleCurve(
                        Measured(current_curve[:,0],MuscleUnits.strain_percent()),
                        Measured(current_curve[:,1],SI.N()),
                        self.geometry.cross_sectional_area,
                        muscle_length,
                    ))

            self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
            self.passive_force_experimental = np.linspace(0, 5, 20)  # force in N
            self.active_list = []
            for file in os.listdir("ExperimentalData/SamuelMuscles/Monocoil/Active"):
                if file.endswith(".txt"):
                    current_curve = np.loadtxt(os.path.join("ExperimentalData/SamuelMuscles/Monocoil/Active", file))
                    self.active_list.append(self.MuscleCurve(
                        Measured(current_curve[:,0],MuscleUnits.strain_percent()),
                        Measured(current_curve[:,1],SI.N()),
                        self.geometry.cross_sectional_area,
                        muscle_length,
                    ))
            self.active_strain_experimental = np.linspace(-0.24, 0.3, 10)  # strain in %
            self.active_force_experimental = np.linspace(0, 5, 20)  # force in N
            temperature_strain = np.loadtxt("ExperimentalData/SamuelMuscles/Monocoil/StrainTemp/data.txt")
            self.temperature_strain = self.MuscleCurve(
                        Measured(temperature_strain[:,0],MiscUnits.celsius()),
                        Measured(temperature_strain[:,1],MuscleUnits.strain_units()),
                        self.geometry.cross_sectional_area,
                        self.geometry.muscle_length,
                    )
            self.post_passive_strain = (
                1.1995 / 10.2
            )  # this is the strain after the muscle is loaded passively




class SamuelPaperMonocoil(HierarchicalMuscleBase):
    def __init__(self,coil_radius_modifier,fiber_radius_modifier,muscle_length,experimental_data=False) -> None:
        HierarchicalMuscleBase.__init__()
        actuation_power = 0.85  # experimental_actuation_slope/actuation_slope_value_at_1
        self.sim_settings = self.SimSettings(
            n_elem_per_coil = 12,
            nu = 3e-3,
            actuation_start_temperature = 25,  # °C
            actuation_end_temperature =  150,  # °C
            actuation_coefficient =  0.043* ((38.89 - 25) ** (1 - actuation_power))/ 100,  # 0.025,0.064*  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_actuation_power = actuation_power,
            E_scale = 1e6,
            radial_noise_scale = 0.0,
            position_noise_scale = 0.0,
            velocity_noise_scale = 0.0,
        )

        # data from Kinetic Research Group
        coils_per_length = 550  # illustrator method #10e3 / 16
        self.fiber_diameter = fiber_radius_modifier*0.8e-3  # 0.8e-3 #0.95 active 1.05 passive
        external_coil_diameter = 2.43e-3  # illustrator method
        self.coil_radius =  coil_radius_modifier*(external_coil_diameter -self.fiber_diameter) / 2  #1.05 active 0.95 passive
        def coil_profile(s):
            self.Geometry.box_profile(box_to_total_length_ratio=0.95, val=self.coil_radius, s=s / muscle_length)

        initial_link_per_fiber_length = 366  # turns/meter #366
        self.geometry = self.Geometry(
            fiber_radius =  self.fiber_diameter / 2,  # m
            radial_profile_list = [coil_profile],  # m
            start_position = np.array([0.0, 0.0, 0.0]),
            direction = np.array([0.0, 0.0, 1.0]),
            normal = np.array([1.0, 0.0, 0.0]),
            angular_offset = 0,  # rad
            muscle_length = muscle_length,  # m
            turns_per_length_list = [coils_per_length],  # turns/m
            initial_link_per_fiber_length = initial_link_per_fiber_length,  # turns/m
            CCW_list = [False],
            n_ply_per_coil_level = [1],
        )
        self.properties = self.MaterialProperties()
        properties = HierarchicalMuscleBase.MaterialProperties()
        connection = HierarchicalMuscleBase.Interaction()
        contact = HierarchicalMuscleBase.Interaction()
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        connection,
        contact,
        )
        
        self.name = "Samuel_monocoil_paper"
        self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
        self.passive_force_experimental = np.linspace(0, 5, 20)  # force in N
        self.active_strain_experimental = np.linspace(-0.24, 0.3, 10)  # strain in %
        self.active_force_experimental = np.linspace(0, 2.2, 20)  # force in N

        if experimental_data == True:
            self.passive_list = []
            self.passive_list.append(
                np.loadtxt(
                        "ExperimentalData/SamuelMuscles/Monocoil/paper_passive.txt"
                )
            )
            self.active_list = []
            self.active_list.append(
                np.loadtxt(
                        "ExperimentalData/SamuelMuscles/Monocoil/paper_active.txt"
                    )
                )
            self.temperature_strain = np.loadtxt(
                "ExperimentalData/SamuelMuscles/Monocoil/StrainTemp/data.txt"
            )
            self.post_passive_strain = (
                1.1995 / 10.2
            )  # this is the strain after the muscle is loaded passively



class SamuelSupercoil(HierarchicalMuscleBase):
    def __init__(self,muscle_length,experimental_data=False) -> None:
        actuation_power = 2.6
        sim_settings = HierarchicalMuscleBase.SimSettings(
            n_elem_per_coil = 24,  # at least 24 for stable coil beyond 30 seconds
            nu = 3e-3,
            actuation_start_temperature = 21,  # °C
            actuation_end_temperature = 150,  # °C
            actuation_coefficient = 0.01* ((53.25 - 21) ** (1 - actuation_power))/ 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_actuation_power = actuation_power,
            E_scale = 1e6,
            radial_noise_scale = 0.0,
            position_noise_scale = 0.0,
            velocity_noise_scale = 0.0,
        )
        fiber_diameter = 0.47e-3
        external_coil_diameter = 2.6188e-3  # from stl file
        internal_coil_diameter = 0.5569e-3  # from stl file
        coil_radius = (
            external_coil_diameter + internal_coil_diameter
        ) / 4  # lower: 1.075 upper:0.925
        ply_external_diameter = (external_coil_diameter - internal_coil_diameter) / 2
        ply_radius = (
            ply_external_diameter - fiber_diameter
        ) / 2  # lower:0.925  upper:1.075
        self.cross_sectional_area = 0.5027
        initial_link_per_fiber_length = 387  # turns/m
        coils_per_length = 1 / (
            1.7e-3
        )  # illustrator 491  #53 / (75.13e-3) #lower: 1.075 upper:0.925
        supercoils_per_length = 8 / (5.4e-3)

        def ply_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(ply_radius, s)

        def coil_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(coil_radius, s) 

        # data from Kinetic Research Group
        geometry = HierarchicalMuscleBase.Geometry(
            fiber_radius =  fiber_diameter / 2,  # m
            radial_profile_list = [coil_radius_profile, ply_radius_profile],
            start_position = np.array([0.0, 0.0, 0.0]),
            direction = np.array([0.0, 0.0, 1.0]),
            normal = np.array([1.0, 0.0, 0.0]),
            angular_offset = np.pi / 2,  # rad
            muscle_length = muscle_length,  # m
            turns_per_length_list = [coils_per_length,supercoils_per_length],  # turns/m
            initial_link_per_fiber_length = initial_link_per_fiber_length,  # turns/m
            CCW_list = [False, False],
            n_ply_per_coil_level = [1, 3],
        )
        properties = self.MaterialProperties(
            youngs_modulus=Measured(2038,SI.Pa("M"))
        )
        properties = HierarchicalMuscleBase.MaterialProperties()
        connection = HierarchicalMuscleBase.Interaction()
        contact = HierarchicalMuscleBase.Interaction()
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        connection,
        contact,
        )
        self.name = "Samuel_supercoil_stl"
        if experimental_data:
            self.passive_list = []
            for file in os.listdir("ExperimentalData/SamuelMuscles/Supercoil/Passive"):
                if file.endswith(".txt"):
                    self.passive_list.append(
                        np.loadtxt(
                            os.path.join(
                                "ExperimentalData/SamuelMuscles/Supercoil/Passive", file
                            )
                        )
                    )
            self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
            self.passive_force_experimental = np.linspace(0, 3, 20)  # force in N
            self.active_list = []
            for file in os.listdir("ExperimentalData/SamuelMuscles/Supercoil/Active"):
                if file.endswith(".txt"):
                    self.active_list.append(
                        np.loadtxt(
                            os.path.join(
                                "ExperimentalData/SamuelMuscles/Supercoil/Active", file
                            )
                        )
                    )
            self.active_strain_experimental = np.linspace(-0.2, 0.3, 20)  # strain in %
            self.active_force_experimental = np.linspace(0, 5, 20)  # force in N
            self.temperature_strain = np.loadtxt(
                "ExperimentalData/SamuelMuscles/Supercoil/StrainTemp/data.txt"
            )
            self.post_passive_strain = (
                0.230988 / 12.3
            )  # this is the strain after the muscle is loaded passively


class SamuelPaperSupercoil(HierarchicalMuscleBase):
    def __init__(self,muscle_length, experimental_data=False) -> None:
        actuation_power = 2.6 
        sim_settings = HierarchicalMuscleBase.SimSettings(
            n_elem_per_coil = 24,  # at least 24 for stable coil beyond 30 seconds
            nu = 3e-3,
            actuation_start_temperature = 21,  # °C
            actuation_end_temperature = 150,  # °C
            actuation_coefficient = 0.014* ((53.25 - 21) ** (1 - actuation_power))/ 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_actuation_power = actuation_power,
            E_scale = 1e6,
            radial_noise_scale = 0.0,
            position_noise_scale = 0.0,
            velocity_noise_scale = 0.0,
        )

        fiber_diameter = 0.47e-3
        external_coil_diameter = 2.6188e-3  # from stl file
        internal_coil_diameter = 0.5569e-3  # from stl file
        coil_radius = (
            external_coil_diameter + internal_coil_diameter
        ) / 4  # lower: 1.075 upper:0.925
        ply_external_diameter = (external_coil_diameter - internal_coil_diameter) / 2
        ply_radius = (
            ply_external_diameter - fiber_diameter
        ) / 2  # lower:0.925  upper:1.075
        self.cross_sectional_area = 0.5027
        initial_link_per_fiber_length = 387  # turns/m
        coils_per_length = 1 / (
            1.7e-3
        )  # illustrator 491  #53 / (75.13e-3) #lower: 1.075 upper:0.925
        supercoils_per_length = 8 / (5.4e-3)

        def ply_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(ply_radius, s)

        def coil_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(
                coil_radius, s
            ) 

        # data from Kinetic Research Group
        geometry = HierarchicalMuscleBase.Geometry(
            fiber_radius = fiber_diameter / 2,  # m
            radial_profile_list = [coil_radius_profile, ply_radius_profile],
            start_position = np.array([0.0, 0.0, 0.0]),
            direction = np.array([0.0, 0.0, 1.0]),
            normal = np.array([1.0, 0.0, 0.0]),
            angular_offset = np.pi / 2,  # rad
            muscle_length = muscle_length,  # m
            turns_per_length_list = [coils_per_length,supercoils_per_length],  # turns/m
            initial_link_per_fiber_length = initial_link_per_fiber_length,  # turns/m
            CCW_list = [False, False],
            n_ply_per_coil_level = [1, 3],
        )
        properties = self.MaterialProperties(
            youngs_modulus=Measured(2038,SI.Pa("M"))
        )
        properties = HierarchicalMuscleBase.MaterialProperties()
        connection = HierarchicalMuscleBase.Interaction()
        contact = HierarchicalMuscleBase.Interaction()
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        connection,
        contact,
        )
        self.name = "Samuel_supercoil_paper"
        if experimental_data:
            self.passive_list = []
            self.passive_list.append(
                np.loadtxt(
                        "ExperimentalData/SamuelMuscles/Supercoil/paper_passive.txt"
                )
            )
            self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
            self.passive_force_experimental = np.linspace(0, 3, 20)  # force in N
            self.active_list = []
            self.active_list.append(
                np.loadtxt(
                        "ExperimentalData/SamuelMuscles/Supercoil/paper_active.txt"
                )
            )
            
            self.active_strain_experimental = np.linspace(-0.2, 0.3, 20)  # strain in %
            self.active_force_experimental = np.linspace(0.75, 2.9, 20)  # force in N
            self.temperature_strain = np.loadtxt(
                "ExperimentalData/SamuelMuscles/Supercoil/StrainTemp/data.txt"
            )
            self.post_passive_strain = 0.1 #rough estimate from figure



class robot_supercoil_paper(HierarchicalMuscleBase):
    def __init__(self,muscle_length, experimental_data=False) -> None:
        HierarchicalMuscleBase.__init__()
        actuation_power = 2.6
        E_scale = 1e4
        muscle_sim_settings_dict = {
            "n_elem_per_coil": 24,  # at least 24 for stable coil beyond 30 seconds
            "nu": 3e-3,
            "actuation_start_temperature": 25,  # °C
            "actuation_end_temperature": 145,  # °C
            "actuation_coefficient": 0.014
            * ((53.25 - 21) ** (1 - actuation_power))
            / 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
            "actuation_actuation_power": actuation_power,
            "E_scale": E_scale,
            "radial_noise_scale": 0.0,
            "position_noise_scale": 0.0,
            "velocity_noise_scale": 0.0,
        }
        length_scale = 1e-3
        fiber_diameter = 0.2*length_scale #Samuel email
        external_coil_diameter = 1.6*length_scale  # from illustrator
        internal_coil_diameter = 0.53*length_scale  # from Samuel email
        coil_radius = (
            external_coil_diameter + internal_coil_diameter
        ) / 4  # lower: 1.075 upper:0.925
        ply_external_diameter = (external_coil_diameter - internal_coil_diameter) / 2
        ply_radius = (
            ply_external_diameter - fiber_diameter
        ) / 2  # lower:0.925  upper:1.075
        self.cross_sectional_area = 3*np.pi*(fiber_diameter**2)/4
        initial_link_per_fiber_length = 387*(1e-3/length_scale)  # turns/m unknown
        coils_per_length = 1 / (1.4*length_scale)  # illustrator  #lower: 1.075 upper:0.925
        supercoils_per_length = 8 / (5.4*length_scale) #9 / (3e-3) # illustrator fuzzy
        # muscle_length = 10e-3

        def ply_radius_profile(s):
            return constant_profile(ply_radius, s)

        def coil_radius_profile(s):
            return constant_profile(
                coil_radius, s
            )  

        # data from Kinetic Research Group
        muscle_geometry_dict = {
            "fiber_radius": fiber_diameter / 2,  # m
            "radial_profile_list": [coil_radius_profile, ply_radius_profile],
            "start_position": np.array([0.0, 0.0, 0.0]),
            "direction": np.array([0.0, 0.0, 1.0]),
            "normal": np.array([1.0, 0.0, 0.0]),
            "angular_offset": np.pi / 2,  # rad
            "muscle_length": muscle_length,  # m
            "turns_per_length_list": [
                coils_per_length,
                supercoils_per_length,
            ],  # turns/m
            "initial_link_per_fiber_length": initial_link_per_fiber_length,  # turns/m
            "CCW_list": [False, False],
            "n_ply_per_coil_level": [1, 3],
        }
        self.sim_settings = Dict2Class(muscle_sim_settings_dict)
        self.geometry = Dict2Class(muscle_geometry_dict)
        self.properties = Dict2Class(nylon_material_properties_dict)
        self.properties.youngs_modulus = 2038e6/E_scale
        self.properties.shear_modulus = (2038e6/E_scale)/ (2 * (1 + 0.5))
        self.name = "robot_supercoil_paper"
        if experimental_data:
            self.passive_list = []
            self.passive_list.append(
                np.loadtxt(
                        "ExperimentalData/SamuelMuscles/Supercoil/paper_robot_passive.txt"
                )
            )
            self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
            self.passive_force_experimental = np.linspace(0, 3, 20)  # force in N
            self.active_list = []
            self.active_list.append(
                np.loadtxt(
                        "ExperimentalData/SamuelMuscles/Supercoil/paper_robot_active.txt"
                )
            )
            
            self.active_strain_experimental = np.linspace(-0.2, 0.3, 20)  # strain in %
            self.active_force_experimental = np.linspace(0.75, 2.9, 20)  # force in N
            self.temperature_strain = np.loadtxt(
                "ExperimentalData/SamuelMuscles/Supercoil/StrainTemp/data.txt"
            )
            self.post_passive_strain = 0.0423674 #from datasheet

class Samuel_supercoil_single_fiber(HierarchicalMuscleBase):
    def __init__(self, muscle_length,experimental_data=False) -> None:
        HierarchicalMuscleBase.__init__()
        actuation_power = 2.6
        muscle_sim_settings_dict = {
            "n_elem_per_coil": 24,  # at least 24 for stable coil beyond 30 seconds
            "nu": 3e-3,
            "actuation_start_temperature": 21,  # °C
            "actuation_end_temperature": 150,  # °C
            "actuation_coefficient": 0.01
            * ((53.25 - 21) ** (1 - actuation_power))
            / 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
            "actuation_actuation_power": actuation_power,
            "E_scale": 1e6,
            "radial_noise_scale": 0.0,
            "position_noise_scale": 0.0,
            "velocity_noise_scale": 0.0,
        }

        fiber_diameter = 0.47e-3
        external_coil_diameter = 2.6188e-3  # from stl file
        internal_coil_diameter = 0.5569e-3  # from stl file
        coil_radius = (external_coil_diameter + internal_coil_diameter) / 4
        ply_external_diameter = (external_coil_diameter - internal_coil_diameter) / 2
        ply_radius = (ply_external_diameter - fiber_diameter) / 2
        self.cross_sectional_area = 0.5027 / 3

        initial_link_per_fiber_length = 387  # turns/meter
        coils_per_length = 1 / (1.7e-3)
        supercoils_per_length = 8 / (5.4e-3)
        supercoils_per_coil_length = (
            supercoils_per_length
            * muscle_length
            / helix_arclength(coils_per_length, coil_radius, muscle_length)
        )

        def ply_radius_profile(s):
            return constant_profile(ply_radius, s)

        def coil_radius_profile(s):
            return constant_profile(
                coil_radius, s
            )  

        # data from Kinetic Research Group
        muscle_geometry_dict = {
            "fiber_radius": fiber_diameter / 2,  # m
            "radial_profile_list": [coil_radius_profile, ply_radius_profile],
            "start_position": np.array([0.0, 0.0, 0.0]),
            "direction": np.array([0.0, 0.0, 1.0]),
            "normal": np.array([1.0, 0.0, 0.0]),
            "angular_offset": np.pi / 2,  # rad
            "muscle_length": muscle_length,  # m
            "turns_per_length_list": [
                coils_per_length,
                supercoils_per_length,
            ],  # turns/m
            "initial_link_per_fiber_length": initial_link_per_fiber_length,  # turns/m
            "CCW_list": [False, False],
            "n_ply_per_coil_level": [1, 1],
        }
        self.sim_settings = Dict2Class(muscle_sim_settings_dict)
        self.geometry = Dict2Class(muscle_geometry_dict)
        self.properties = Dict2Class(nylon_material_properties_dict)
        if experimental_data:
            self.name = "Samuel_supercoil_single_fiber"
            self.experimental_tensile_test_single_fiber = np.loadtxt(
                "ExperimentalData/SamuelMuscles/Supercoil/supercoiled_one_fiber_tensile_test.txt"
            )
            self.strain_experimental = np.linspace(0, 0.35, 6)
            self.passive_force_experimental = np.linspace(0, 0.35, 6)
            self.active_force_experimental = np.array(
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
            )
            self.active_force_curve_2 = np.loadtxt(
                "ExperimentalData/SamuelMuscles/Supercoil/super_122mm_4.txt"
            )

