from elastica import CallBackBaseClass
from svt import Measured,Unit

class MuscleRodCallBack(CallBackBaseClass):
    """ 
    Callback class for muscle rods
    """
    def __init__(
        self,
        unit_collection:Unit.Collection,
        step_skip: int,
        analysis_dict: dict,
        rendering_dict: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.analysis_dict = analysis_dict
        self.rendering_dict = rendering_dict
        self.unit_collection = unit_collection

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:
            self.analysis_dict["time"].append(Measured(time,self.unit_collection["time"]))
            self.rendering_dict["time"].append(time)
            self.rendering_dict["step"].append(current_step)
            self.analysis_dict["position"].append(Measured(system.position_collection.copy(),self.unit_collection["length"]))
            self.rendering_dict["position"].append(system.position_collection.copy())
            self.analysis_dict["velocity"].append(Measured(system.velocity_collection.copy(),self.unit_collection["length"]/self.unit_collection["time"]))
            self.analysis_dict["acceleration"].append(
               Measured(system.acceleration_collection.copy(),self.unit_collection["length"]/self.unit_collection["time"]**2)
            )
            self.analysis_dict["radius"].append(Measured(system.radius.copy(),self.unit_collection["length"]))
            self.analysis_dict["com"].append(Measured(system.compute_position_center_of_mass(),self.unit_collection["length"]))
            self.analysis_dict["com_velocity"].append(
                Measured(system.compute_velocity_center_of_mass(),self.unit_collection["length"]/self.unit_collection["time"])
            )

            total_energy = (
                system.compute_translational_energy()
                + system.compute_rotational_energy()
                + system.compute_bending_energy()
                + system.compute_shear_energy()
            )
            self.analysis_dict["total_energy"].append(Measured(total_energy,(self.unit_collection["mass"]*self.unit_collection["length"]**2)/self.unit_collection["time"]**2))
            self.analysis_dict["directors"].append(system.director_collection.copy())
            self.rendering_dict["directors"].append(system.director_collection.copy())
            self.analysis_dict["internal_force"].append(Measured(system.internal_forces.copy(),(self.unit_collection["mass"]*self.unit_collection["length"])/self.unit_collection["time"]**2))
            self.analysis_dict["external_force"].append(Measured(system.external_forces.copy(),(self.unit_collection["mass"]*self.unit_collection["length"])/self.unit_collection["time"]**2))

            return

