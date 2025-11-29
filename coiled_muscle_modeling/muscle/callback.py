from elastica import CallBackBaseClass
from svt import Measured,Unit

class AnalysisDict(dict):
    def __init__(self,unit_collection):
        super().__init__()
        super().__setitem__("time",[])
        super().__setitem__("position",[])
        super().__setitem__("velocity",[])
        super().__setitem__("acceleration",[])
        super().__setitem__("internal_force",[])
        super().__setitem__("external_force",[])
        super().__setitem__("unit_collection", unit_collection)
    
    def convert_to_measured(self):
        super().__setitem__("time",Measured.array(self.time,self.unit_collection["time"]))
        super().__setitem__("position",Measured.array(self.position,self.unit_collection["length"]))
        super().__setitem__("velocity",Measured.array(self.velocity,self.unit_collection["length"]/self.unit_collection["time"]))
        super().__setitem__("acceleration",Measured.array(self.acceleration,self.unit_collection["length"]/self.unit_collection["time"]**2))
        super().__setitem__("internal_force",Measured.array(self.internal_force,self.unit_collection["mass"]*self.unit_collection["length"]/self.unit_collection["time"]**2))
        super().__setitem__("external_force",Measured.array(self.external_force,self.unit_collection["mass"]*self.unit_collection["length"]/self.unit_collection["time"]**2))


class MuscleRodCallBack(CallBackBaseClass):
    """ 
    Callback class for muscle rods
    """
    def __init__(
        self,
        step_skip: int,
        analysis_dict: dict,
        rendering_dict: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.analysis_dict = analysis_dict
        self.rendering_dict = rendering_dict

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:

            #for rendering
            self.rendering_dict["time"].append(time)
            self.rendering_dict["step"].append(current_step)
            self.rendering_dict["position"].append(system.position_collection.copy())
            self.rendering_dict["radius"].append(system.radius.copy())
            self.rendering_dict["directors"].append(system.director_collection.copy())
            self.rendering_dict["com"].append(system.compute_position_center_of_mass())


            #for analysis
            self.analysis_dict["time"].append(time)
            self.analysis_dict["position"].append(system.position_collection.copy())
            self.analysis_dict["velocity"].append(system.velocity_collection.copy())
            self.analysis_dict["acceleration"].append(system.acceleration_collection.copy())
            # self.analysis_dict["directors"].append(system.director_collection.copy())
            self.analysis_dict["internal_force"].append(system.internal_forces.copy())
            self.analysis_dict["external_force"].append(system.external_forces.copy())

            return



class RodCallBack(CallBackBaseClass):
    """ 
    Callback class for muscle rods
    """
    def __init__(
        self,
        step_skip: int,
        rendering_dict: dict):
        CallBackBaseClass.__init__(self)
        self.every = step_skip
        self.rendering_dict = rendering_dict

    def make_callback(self, system, time, current_step: int):
        if current_step % self.every == 0:

            #for rendering
            self.rendering_dict["time"].append(time)
            self.rendering_dict["step"].append(current_step)
            self.rendering_dict["position"].append(system.position_collection.copy())
            self.rendering_dict["radius"].append(system.radius.copy())
            self.rendering_dict["directors"].append(system.director_collection.copy())
            self.rendering_dict["com"].append(system.compute_position_center_of_mass())
            return

