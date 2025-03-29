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
        callback_params: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.callback_params = callback_params
        self.unit_collection = unit_collection

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:
            self.callback_params["time"].append(Measured(time,self.unit_collection["time"]))
            self.callback_params["step"].append(current_step)
            self.callback_params["position"].append(Measured(system.position_collection.copy(),self.unit_collection["length"]))
            self.callback_params["velocity"].append(Measured(system.velocity_collection.copy(),self.unit_collection["length"]/self.unit_collection["time"]))
            self.callback_params["acceleration"].append(
               Measured(system.acceleration_collection.copy(),self.unit_collection["length"]/self.unit_collection["time"]**2)
            )
            self.callback_params["radius"].append(Measured(system.radius.copy(),self.unit_collection["length"]))
            self.callback_params["com"].append(Measured(system.compute_position_center_of_mass(),self.unit_collection["length"]))
            self.callback_params["com_velocity"].append(
                Measured(system.compute_velocity_center_of_mass(),self.unit_collection["length"]/self.unit_collection["time"])
            )

            total_energy = (
                system.compute_translational_energy()
                + system.compute_rotational_energy()
                + system.compute_bending_energy()
                + system.compute_shear_energy()
            )
            self.callback_params["total_energy"].append(Measured(total_energy,(self.unit_collection["mass"]*self.unit_collection["length"]**2)/self.unit_collection["time"]**2))
            self.callback_params["directors"].append(system.director_collection.copy())
            self.callback_params["internal_force"].append(Measured(system.internal_forces.copy(),(self.unit_collection["mass"]*self.unit_collection["length"])/self.unit_collection["time"]**2))
            self.callback_params["external_force"].append(Measured(system.external_forces.copy(),(self.unit_collection["mass"]*self.unit_collection["length"])/self.unit_collection["time"]**2))

            return

