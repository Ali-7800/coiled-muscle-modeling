"""To store muscle data from Kinetic Materials Research Group using HierarchicalMuscleBase"""

import numpy as np
import os
import dill
from coiled_muscle_modeling.muscle.property_base import HierarchicalMuscleBase
from svt import Unit,Measured,SI,MiscUnits
from coiled_muscle_modeling.muscle.units import MuscleUnits
from coiled_muscle_modeling.post_processing.curve_plotting import MuscleCurve
from coiled_muscle_modeling.muscle.connection_models import MultiFixedElementParallelConnectionModel
from coiled_muscle_modeling.muscle.interaction_blocks import *
library_path = os.path.dirname(os.path.realpath(__file__))

def load_paper_curve(muscle:str,state:str):
    """
    Loads a stress-strain curve measured for the paper.
    muscle is "Monocoil" or "Supercoil", and state is "passive" or "active".
    """
    return load_experimental_curve(
        muscle,
        "paper_{0}.txt".format(state),
        MuscleUnits.strain_percent(),
        MuscleUnits.MPa(),
        state.capitalize(),
    )

def load_strain_temperature_curve(muscle:str):
    """
    Loads the measured strain of a muscle as a function of its temperature.
    muscle is "Monocoil" or "Supercoil".
    """
    return load_experimental_curve(
        muscle,
        "strain_temperature.txt",
        MiscUnits.celsius(),
        MuscleUnits.strain_units(),
        "Strain-temperature",
    )

def load_experimental_list(muscle:str,state:str):
    """
    Loads the 10 repeated strain-force measurements of a muscle.
    muscle is "Monocoil" or "Supercoil", and state is "passive" or "active".
    """
    return [
        load_experimental_curve(
            muscle,
            os.path.join(state.capitalize(),"{0}.txt".format(i)),
            MuscleUnits.strain_percent(),
            SI.N(),
            "{0} {1}".format(state.capitalize(),i),
        )
        for i in range(1,11)
    ]

def load_experimental_curve(muscle:str,file_name:str,x_unit,y_unit,name:str):
    return MuscleCurve.from_text(
        os.path.join(library_path,"experimental_data","SamuelMuscles",muscle,file_name),
        x_unit=x_unit,
        y_unit=y_unit,
        cross_sectional_area=Measured(0.5027,SI.m("m")**2),
        type="Experiment",
        name=name,
    )

class SamuelMonocoil(HierarchicalMuscleBase):
    def __init__(self,
                 unit_collection:Unit.Collection,
                 coil_radius_modifier:float,
                 fiber_radius_modifier:float,
                 muscle_length:float,
                 ) -> None:

        actuation_power = 0.85
        sim_settings = HierarchicalMuscleBase.SimSettings(
            unit_collection,
            n_elem_per_coil= 12,
            actuation_start_temperature= Measured(25,MiscUnits.celsius()),  # °C
            actuation_end_temperature= Measured(150,MiscUnits.celsius()),  # °C
            actuation_coefficient= 0.061
            * ((38.89 - 25) ** (1 - actuation_power))
            / 100,  # 0.025,0.064*  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_power= actuation_power,
            E_scale= 1e6,
        ) 
        damping = HierarchicalMuscleBase.Damping(
            nu=3e-3
        )

        # data from Kinetic Research Group
        # coils_per_length = Measured(0.55,1/MuscleUnits.mm())  # illustrator method #10e3 / 16
        coils_per_length = Measured(1,1/MuscleUnits.mm())  # illustrator method #10e3 / 16
        fiber_diameter = fiber_radius_modifier*Measured(0.8,MuscleUnits.mm())  # 0.8e-3 #0.95 active 1.05 passive
        external_coil_diameter = Measured(2.43,MuscleUnits.mm())  # illustrator method
        coil_radius =  coil_radius_modifier*(external_coil_diameter - fiber_diameter) / 2  #1.05 active 0.95 passive
        muscle_length.match_unit_to(unit_collection)
        def coil_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(coil_radius, s,unit_collection)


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
        properties = HierarchicalMuscleBase.MaterialProperties(unit_collection)
        connection_model = HierarchicalMuscleBase.NoInteractionModel() #only one fiber so no connection needed
        self_contact_model = HierarchicalMuscleBase.NoInteractionModel()
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings=sim_settings,
        geometry=geometry,
        properties=properties,
        damping=damping,
        connection_model=connection_model,
        self_contact_model=self_contact_model,
        unit_collection=unit_collection,
        )
        self.name = "Samuel_monocoil"

        self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in mm/mm
        self.passive_force_experimental = np.linspace(0, 5, 20)  # force in N
        self.active_strain_experimental = np.linspace(-0.24, 0.3, 10)  # strain in mm/mm
        self.active_force_experimental = np.linspace(0, 2.2, 20)  # force in N
        self.post_passive_strain = (
            1.1995 / 10.2
        )  # this is the strain after the muscle is loaded passively

    @staticmethod 
    def experimental_passive_list():
        return load_experimental_list("Monocoil","passive")
    
    @staticmethod
    def experimental_active_list():
        return load_experimental_list("Monocoil","active")

    @staticmethod 
    def experimental_stran_temp():
        return load_strain_temperature_curve("Monocoil")
    



class SamuelPaperMonocoil(HierarchicalMuscleBase):
    def __init__(self,
                coil_radius_modifier,
                fiber_radius_modifier,
                muscle_length,
                unit_collection) -> None:
        actuation_power = 0.85  # experimental_actuation_slope/actuation_slope_value_at_1
        sim_settings = HierarchicalMuscleBase.SimSettings(
            unit_collection=unit_collection,
            n_elem_per_coil = 12,
            actuation_start_temperature= Measured(25,MiscUnits.celsius()),  # °C
            actuation_end_temperature= Measured(150,MiscUnits.celsius()),  # °C
            actuation_coefficient =  0.043* ((38.89 - 25) ** (1 - actuation_power))/ 100,  # 0.025,0.064*  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_power = actuation_power,
            E_scale = 1e6,
            radial_noise_scale = 0.0,
            position_noise_scale = 0.0,
            velocity_noise_scale = 0.0,
        )

        

        # data from Kinetic Research Group
        coils_per_length = Measured(0.55,1/MuscleUnits.mm())   # illustrator method #10e3 / 16
        self.fiber_diameter = fiber_radius_modifier*Measured(0.8,MuscleUnits.mm())  # 0.8e-3 #0.95 active 1.05 passive
        external_coil_diameter = Measured(2.43,MuscleUnits.mm())  # illustrator method
        self.coil_radius =  coil_radius_modifier*(external_coil_diameter -self.fiber_diameter) / 2  #1.05 active 0.95 passive
        muscle_length.match_unit_to(unit_collection)
        def coil_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(self.coil_radius, s,unit_collection)

        initial_link_per_fiber_length = Measured(0.366,1/MuscleUnits.mm())   # turns/meter #366
        geometry = HierarchicalMuscleBase.Geometry(
            unit_collection,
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
        properties = HierarchicalMuscleBase.MaterialProperties(
            unit_collection=unit_collection,
            youngs_modulus=Measured(2038,SI.Pa("M"))
        )
        connection = HierarchicalMuscleBase.NoInteractionModel()
        contact = HierarchicalMuscleBase.NoInteractionModel()
        damping = HierarchicalMuscleBase.Damping(
            nu = 3e-3,
        )
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        damping,
        connection,
        contact,
        unit_collection=unit_collection,
        )
        
        self.name = "SamuelPaperMonocoil"
        self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in mm/mm
        # self.passive_force_experimental = np.linspace(0, 100, 20)  # force in N
        self.passive_force_experimental = np.linspace(0,3.5, 20)  # force in N
        self.active_strain_experimental = np.linspace(-0.24, 0.3, 10)  # strain in mm/mm
        self.active_force_experimental = np.linspace(0, 2.2, 20)  # force in N
        self.post_passive_strain = (
            1.1995 / 10.2
        )  # this is the strain after the muscle is loaded passively


    @staticmethod 
    def experimental_passive_curve():
        return load_paper_curve("Monocoil","passive")

    @staticmethod 
    def experimental_active_curve():
        return load_paper_curve("Monocoil","active")
    

    @staticmethod 
    def experimental_passive_list():
        return load_experimental_list("Monocoil","passive")
    
    @staticmethod
    def experimental_active_list():
        return load_experimental_list("Monocoil","active")

    @staticmethod 
    def experimental_stran_temp():
        return load_strain_temperature_curve("Monocoil")
    
        


class SamuelSupercoil(HierarchicalMuscleBase):
    def __init__(self,muscle_length) -> None:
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
        connection = MultiFixedElementParallelConnectionModel(
            central_connection_blocks=InteractionBlockCollection(
                distance_block=Surface2SurfaceDistanceBlock,
                adhesion_block=TractionSeparationAdhesion(k=1.5e1,decay_factor=2.5e-5,separation_distance=5e-4),
                contact_block=ContactBlock(k_repulsive=1e1),
                friction_block=ViscousDampingWithSlidingFriction(friction_coefficient=0.5,velocity_damping_coefficient=1e5),
                torque_block=Surface2SurfaceOrientationPreservingTorque(),
            ),
            neighbor_connection_blocks=InteractionBlockCollection(
                distance_block=DistanceBlock,
                adhesion_block=TractionSeparationAdhesion(k=1.5e1,decay_factor=2.5e-7,separation_distance=3.58e-4),
                contact_block=ContactBlock(k_repulsive=1e1),
                friction_block=ViscousDampingWithSlidingFriction(friction_coefficient=0.5,velocity_damping_coefficient=1e5),
                torque_block=Surface2SurfaceOrientationPreservingTorque(),
            ),
            n_neighbors=1,
        )
        contact = HierarchicalMuscleBase.NoInteractionModel()
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        connection,
        contact,
        )
        self.name = "Samuel_supercoil_stl"
        self.post_passive_strain = (
            0.230988 / 12.3
        )  # this is the strain after the muscle is loaded passively

    @staticmethod 
    def experimental_passive_list():
        return load_experimental_list("Supercoil","passive")
    
    @staticmethod
    def experimental_active_list():
        return load_experimental_list("Supercoil","active")

    @staticmethod 
    def experimental_stran_temp():
        return load_strain_temperature_curve("Supercoil")
    
        
class SamuelPaperSupercoil(HierarchicalMuscleBase):
    def __init__(self,
                unit_collection:Unit.Collection,
                muscle_length:Measured) -> None:
        actuation_power = 2.6 
        sim_settings = HierarchicalMuscleBase.SimSettings(
            unit_collection=unit_collection,
            n_elem_per_coil = 24,  # at least 24 for stable coil beyond 30 seconds
            actuation_start_temperature= Measured(21,MiscUnits.celsius()),  # °C
            actuation_end_temperature= Measured(150,MiscUnits.celsius()),  # °C
            actuation_coefficient = 0.014* ((53.25 - 21) ** (1 - actuation_power))/ 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_power = actuation_power,
            E_scale = 1e6,
            radial_noise_scale = 0.0,
            position_noise_scale = 0.0,
            velocity_noise_scale = 0.0,
        )

        fiber_diameter = Measured(0.47,MuscleUnits.mm())
        external_coil_diameter = Measured(2.6188,MuscleUnits.mm())  # from stl file
        internal_coil_diameter = Measured(0.5569,MuscleUnits.mm())  # from stl file
        coil_radius = (
            external_coil_diameter + internal_coil_diameter
        ) / 4  # lower: 1.075 upper:0.925
        ply_external_diameter = (external_coil_diameter - internal_coil_diameter) / 2
        ply_radius = (
            ply_external_diameter - fiber_diameter
        ) / 2  # lower:0.925  upper:1.075
        initial_link_per_fiber_length = Measured(0.387,1/MuscleUnits.mm()) # turns/m
        coils_per_length = Measured(1 / (1.7),1/MuscleUnits.mm())  # illustrator 491  #53 / (75.13e-3) #lower: 1.075 upper:0.925
        supercoils_per_length = Measured(8 / (5.4),1/MuscleUnits.mm()) 

        def ply_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(ply_radius, s,unit_collection)

        def coil_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(
                coil_radius, s,unit_collection
            ) 

        # data from Kinetic Research Group
        geometry = HierarchicalMuscleBase.Geometry(
            unit_collection=unit_collection,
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
        properties = HierarchicalMuscleBase.MaterialProperties(
            unit_collection=unit_collection,
            youngs_modulus=Measured(2038,SI.Pa("M"))
        )
        scaling_factor = (geometry.cross_sectional_area*properties.youngs_modulus/(sim_settings.E_scale*geometry.n_rods)).value
        n_elem = sim_settings.n_elem_per_coil*geometry.turns_per_length_list[0]*geometry.muscle_length
        fiber_length = geometry.helix_arclength(geometry.turns_per_length_list[0], geometry.fiber_radius, geometry.muscle_length)
        separation_distance = np.sqrt((4.7e-4)**2+(fiber_length/(2*n_elem))**2)
        print(scaling_factor)
        connection = MultiFixedElementParallelConnectionModel(
            # central_connection_blocks=InteractionBlockCollection(
            #     distance_block=Surface2SurfaceDistanceBlock,
            #     adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-5,separation_distance=5e-4),
            #     contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
            #     friction_block=ViscousDampingWithSlidingFriction(friction_coefficient=0.5,velocity_damping_coefficient=1e5),
            #     torque_block=Surface2SurfaceOrientationPreservingTorque(),
            # ),
            central_connection_blocks=InteractionBlockCollection(
                distance_block=Surface2SurfaceDistanceBlock,
                adhesion_block=LinearAdhesion(1.5e1*scaling_factor),
                contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
                friction_block=FrictionBlock(),
                torque_block=Surface2SurfaceOrientationPreservingTorque(),
            ),
            neighbor_connection_blocks=InteractionBlockCollection(
                distance_block=DistanceBlock,
                adhesion_block=AdhesionBlock(),
                contact_block=OffsetHertzianBlock(k_repulsive=1e7*scaling_factor,separation_distance=3.58e-4),
                friction_block=FrictionBlock(),
                torque_block=TorqueBlock(),
            ),
            # central_connection_blocks=InteractionBlockCollection(
            #     distance_block=Surface2SurfaceDistanceBlock,
            #     # adhesion_block=LinearAdhesion(1.5e1*scaling_factor),
            #     adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-5,separation_distance=2e-4),
            #     contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
            #     friction_block=FrictionBlock(),
            #     torque_block=Surface2SurfaceOrientationPreservingTorque(),
            # ),
            # neighbor_connection_blocks=InteractionBlockCollection(
            #     distance_block=DistanceBlock,
            #     # adhesion_block=TractionSeparationAdhesion(k=-1.5e1*scaling_factor,decay_factor=2.5e-7,separation_distance=3.58e-4),
            #     adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-5,separation_distance=2e-4),
            #     # adhesion_block=AdhesionBlock(),
            #     contact_block=OffsetHertzianBlock(k_repulsive=1e7*scaling_factor,separation_distance=3.58e-4),
            #     friction_block=FrictionBlock(),
            #     torque_block=TorqueBlock(),
            # ),
            n_neighbors=1,
        )
        contact = HierarchicalMuscleBase.NoInteractionModel()
        damping = HierarchicalMuscleBase.Damping(
            nu = 3e-3,
        )
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        damping,
        connection,
        contact,
        unit_collection=unit_collection,
        )
        self.name = "SamuelPaperSupercoil"
        self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
        self.passive_force_experimental = np.linspace(0, 3, 20)  # force in N
        # self.passive_force_experimental = np.linspace(0, 100, 20)  # force in N
        # self.passive_force_experimental = 1.0*np.array(list(range(0,24,2))+list(range(25,105,10)))  # force in N
        # print(self.passive_force_experimental[19])
        self.active_strain_experimental = np.linspace(-0.24, 0.3, 10)  # strain in %
        self.active_force_experimental = np.linspace(0, 3, 20)  # force in N
        self.post_passive_strain = 0.07 #rough estimate from figure
            
    @staticmethod 
    def experimental_passive_curve():
        return load_paper_curve("Supercoil","passive")
    
    @staticmethod 
    def experimental_active_curve():
        return load_paper_curve("Supercoil","active")
    
    @staticmethod
    def experimental_passive_list():
        return load_experimental_list("Supercoil","passive")

    @staticmethod
    def experimental_active_list():
        return load_experimental_list("Supercoil","active")

    @staticmethod 
    def experimental_stran_temp():
        return load_strain_temperature_curve("Supercoil")
    



# class robot_supercoil_paper(HierarchicalMuscleBase):
#     def __init__(self,muscle_length, experimental_data=False) -> None:
#         HierarchicalMuscleBase.__init__()
#         actuation_power = 2.6
#         E_scale = 1e4
#         muscle_sim_settings_dict = {
#             "n_elem_per_coil": 24,  # at least 24 for stable coil beyond 30 seconds
#             "nu": 3e-3,
#             "actuation_start_temperature": 25,  # °C
#             "actuation_end_temperature": 145,  # °C
#             "actuation_coefficient": 0.014
#             * ((53.25 - 21) ** (1 - actuation_power))
#             / 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
#             "actuation_actuation_power": actuation_power,
#             "E_scale": E_scale,
#             "radial_noise_scale": 0.0,
#             "position_noise_scale": 0.0,
#             "velocity_noise_scale": 0.0,
#         }
#         length_scale = 1e-3
#         fiber_diameter = 0.2*length_scale #Samuel email
#         external_coil_diameter = 1.6*length_scale  # from illustrator
#         internal_coil_diameter = 0.53*length_scale  # from Samuel email
#         coil_radius = (
#             external_coil_diameter + internal_coil_diameter
#         ) / 4  # lower: 1.075 upper:0.925
#         ply_external_diameter = (external_coil_diameter - internal_coil_diameter) / 2
#         ply_radius = (
#             ply_external_diameter - fiber_diameter
#         ) / 2  # lower:0.925  upper:1.075
#         self.cross_sectional_area = 3*np.pi*(fiber_diameter**2)/4
#         initial_link_per_fiber_length = 387*(1e-3/length_scale)  # turns/m unknown
#         coils_per_length = 1 / (1.4*length_scale)  # illustrator  #lower: 1.075 upper:0.925
#         supercoils_per_length = 8 / (5.4*length_scale) #9 / (3e-3) # illustrator fuzzy
#         # muscle_length = 10e-3

#         def ply_radius_profile(s):
#             return constant_profile(ply_radius, s)

#         def coil_radius_profile(s):
#             return constant_profile(
#                 coil_radius, s
#             )  

#         # data from Kinetic Research Group
#         muscle_geometry_dict = {
#             "fiber_radius": fiber_diameter / 2,  # m
#             "radial_profile_list": [coil_radius_profile, ply_radius_profile],
#             "start_position": np.array([0.0, 0.0, 0.0]),
#             "direction": np.array([0.0, 0.0, 1.0]),
#             "normal": np.array([1.0, 0.0, 0.0]),
#             "angular_offset": np.pi / 2,  # rad
#             "muscle_length": muscle_length,  # m
#             "turns_per_length_list": [
#                 coils_per_length,
#                 supercoils_per_length,
#             ],  # turns/m
#             "initial_link_per_fiber_length": initial_link_per_fiber_length,  # turns/m
#             "CCW_list": [False, False],
#             "n_ply_per_coil_level": [1, 3],
#         }
#         self.sim_settings = Dict2Class(muscle_sim_settings_dict)
#         self.geometry = Dict2Class(muscle_geometry_dict)
#         self.properties = Dict2Class(nylon_material_properties_dict)
#         self.properties.youngs_modulus = 2038e6/E_scale
#         self.properties.shear_modulus = (2038e6/E_scale)/ (2 * (1 + 0.5))
#         self.name = "robot_supercoil_paper"
#         if experimental_data:
#             self.passive_list = []
#             self.passive_list.append(
#                 np.loadtxt(
#                         "ExperimentalData/SamuelMuscles/Supercoil/paper_robot_passive.txt"
#                 )
#             )
#             self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
#             self.passive_force_experimental = np.linspace(0, 3, 20)  # force in N
#             self.active_list = []
#             self.active_list.append(
#                 np.loadtxt(
#                         "ExperimentalData/SamuelMuscles/Supercoil/paper_robot_active.txt"
#                 )
#             )
            
#             self.active_strain_experimental = np.linspace(-0.2, 0.3, 20)  # strain in %
#             self.active_force_experimental = np.linspace(0.75, 2.9, 20)  # force in N
#             self.temperature_strain = np.loadtxt(
#                 "ExperimentalData/SamuelMuscles/Supercoil/StrainTemp/data.txt"
#             )
#             self.post_passive_strain = 0.0423674 #from datasheet


class SpiralMonocoil(HierarchicalMuscleBase):
    def __init__(self,
                unit_collection:Unit.Collection,
                muscle_length:Measured) -> None:
        actuation_power = 2.6 
        sim_settings = HierarchicalMuscleBase.SimSettings(
            unit_collection=unit_collection,
            n_elem_per_coil = 48,  # at least 24 for stable coil beyond 30 seconds
            actuation_start_temperature= Measured(21,MiscUnits.celsius()),  # °C
            actuation_end_temperature= Measured(150,MiscUnits.celsius()),  # °C
            actuation_coefficient = 0.014* ((53.25 - 21) ** (1 - actuation_power))/ 100,  # 0.025,  # result from tuning to no_strain_actuation_force (0.21/8)/95
            actuation_power = actuation_power,
            E_scale = 1e6,
            radial_noise_scale = 0.0,
            position_noise_scale = 0.0,
            velocity_noise_scale = 0.0,
        )

        fiber_diameter = Measured(0.47,MuscleUnits.mm())
        ply_radius = Measured(0.5,MuscleUnits.mm())
        self.ply_radius = ply_radius.value
        coil_radius = Measured(2.5,MuscleUnits.mm())+ply_radius
        
        initial_link_per_fiber_length = Measured(0.387,1/MuscleUnits.mm()) # turns/m
        coils_per_length = Measured(1 / (10),1/MuscleUnits.mm())  # illustrator 491  #53 / (75.13e-3) #lower: 1.075 upper:0.925
        supercoils_per_length = Measured(6,1/MuscleUnits.mm()) 

        def ply_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(ply_radius, s,unit_collection)

        def coil_radius_profile(s):
            return HierarchicalMuscleBase.Geometry.constant_profile(
                coil_radius, s,unit_collection
            ) 

        # data from Kinetic Research Group
        geometry = HierarchicalMuscleBase.Geometry(
            unit_collection=unit_collection,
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
            n_ply_per_coil_level = [1, 1],
        )
        properties = HierarchicalMuscleBase.MaterialProperties(
            unit_collection=unit_collection,
            youngs_modulus=Measured(2038,SI.Pa("M"))
        )
        scaling_factor = (geometry.cross_sectional_area*properties.youngs_modulus/(sim_settings.E_scale*geometry.n_rods)).value
        print(scaling_factor)
        connection = MultiFixedElementParallelConnectionModel(
            central_connection_blocks=InteractionBlockCollection(
                distance_block=Surface2SurfaceDistanceBlock,
                adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-5,separation_distance=5e-4),
                contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
                friction_block=ViscousDampingWithSlidingFriction(friction_coefficient=0.5,velocity_damping_coefficient=1e5),
                torque_block=Surface2SurfaceOrientationPreservingTorque(),
            ),
            # central_connection_blocks=InteractionBlockCollection(
            #     distance_block=DistanceBlock,
            #     adhesion_block=AdhesionBlock(),
            #     contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
            #     friction_block=FrictionBlock(),
            #     torque_block=TorqueBlock(),
            # ),
            neighbor_connection_blocks=InteractionBlockCollection(
                distance_block=Surface2SurfaceDistanceBlock,
                adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-5,separation_distance=5e-4),
                contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
                friction_block=ViscousDampingWithSlidingFriction(friction_coefficient=0.5,velocity_damping_coefficient=1e5),
                torque_block=Surface2SurfaceOrientationPreservingTorque(),
            ),
            # neighbor_connection_blocks=InteractionBlockCollection(
            #     distance_block=DistanceBlock,
            #     # adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-7,separation_distance=3.58e-4),
            #     adhesion_block=TractionSeparationAdhesion(k=1.5e1*scaling_factor,decay_factor=2.5e-7,separation_distance=3.59e-4),
            #     contact_block=ContactBlock(k_repulsive=1e1*scaling_factor),
            #     friction_block=ViscousDampingWithSlidingFriction(friction_coefficient=0.5,velocity_damping_coefficient=1e5),
            #     torque_block=TorqueBlock(),
            # ),
            n_neighbors=1,
        )
        contact = HierarchicalMuscleBase.NoInteractionModel()
        damping = HierarchicalMuscleBase.Damping(
            nu = 3e-3,
        )
        HierarchicalMuscleBase.__init__(
        self,
        sim_settings,
        geometry,
        properties,
        damping,
        connection,
        contact,
        unit_collection=unit_collection,
        )
        self.name = "SprialMonocoil"
        self.passive_strain_experimental = np.linspace(0, 0.20, 20)  # strain in %
        self.passive_force_experimental = np.linspace(0, 3, 20)  # force in N
        self.post_passive_strain = 0.1 #rough estimate from figure
    
    @staticmethod 
    def experimental_passive_curve():
        return load_paper_curve("Supercoil","passive")
    
    @staticmethod
    def experimental_active_list():
        return load_experimental_list("Supercoil","active")

    @staticmethod 
    def experimental_stran_temp():
        return load_strain_temperature_curve("Supercoil")
    