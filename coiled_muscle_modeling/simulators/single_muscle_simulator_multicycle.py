import numpy as np
from typing import Callable
from svt import Check
from coiled_muscle_modeling.muscle import (
    EndpointForcesWithStartTime,
    HierarchicalMuscleBase,
)
from coiled_muscle_modeling.simulators.single_muscle_simulator import (
    SingleMuscleSimSettings,
    run_single_muscle,
)


class SingleMuscleMulticycleSimSettings(SingleMuscleSimSettings):
    def __init__(self, sim_name: str, additional_identifier: str, final_time: float, constrain_settings, forcing_settings, actuation_settings, post_processing_settings) -> None:
        super().__init__(sim_name, additional_identifier, final_time, constrain_settings, forcing_settings, actuation_settings, post_processing_settings)

    class ForcingSettings(SingleMuscleSimSettings.ForcingSettings):
        def __init__(self,
                    force_magnitude:float,
                    desired_muscle_strain:float,
                    start_force_direction:np.ndarray,
                    end_force_direction:np.ndarray,
                    ramp_up_duration:float,
                    n_cycles:int,
                    rest_duration:float,
                    force_mag_func:Callable[[int,float], float],
                    forcing_duration_func:Callable[[int], float],
                    forcing_start_time=0.0,
    ) -> None:
            self.force_magnitude = force_magnitude
            self.desired_muscle_strain = desired_muscle_strain
            self.start_force_direction = start_force_direction
            self.end_force_direction = end_force_direction
            Check.condition(ramp_up_duration>0,ValueError,"ramp_up_duration must be greater than 0")
            self.ramp_up_duration = ramp_up_duration
            Check.condition(forcing_start_time>=0,ValueError,"forcing_start_time must be greater than or equal to 0")
            self.forcing_start_time = forcing_start_time
            Check.condition(rest_duration>0,ValueError,"rest_duration must be greater than 0")
            self.rest_duration = rest_duration
            Check.condition(isinstance(n_cycles, int),ValueError,"n_cycles must be an integer")
            self.n_cycles = n_cycles
            self.force_mag_func = force_mag_func
            self.forcing_duration_func = forcing_duration_func


def add_cyclic_forces(simulation, muscle, muscle_base, forcing_settings):
    """Pulls the two ends of the muscle and releases them, once for each cycle."""
    for cycle in range(forcing_settings.n_cycles):
        force = forcing_settings.force_mag_func(cycle, forcing_settings.force_magnitude)
        start_time = forcing_settings.forcing_start_time + cycle * (
            forcing_settings.forcing_duration_func(cycle - 1)
            + forcing_settings.rest_duration
        )
        muscle.add_forcing_to_muscle(
            simulation,
            EndpointForcesWithStartTime,
            start_force=force * forcing_settings.start_force_direction,
            end_force=force * forcing_settings.end_force_direction,
            ramp_up_time=forcing_settings.ramp_up_duration,
            ramp_down_time=forcing_settings.ramp_up_duration,
            start_time=start_time,
            end_time=start_time + forcing_settings.forcing_duration_func(cycle),
        )


def muscle_stretching_actuation_simulator_multicycle(
    input_muscle_base: HierarchicalMuscleBase,  # the type of muscle used
    sim_settings: SingleMuscleMulticycleSimSettings,
):
    """Pulls and releases one muscle several times."""
    return run_single_muscle(input_muscle_base, sim_settings, add_cyclic_forces)
