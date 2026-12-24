"""
The coiled and supercoiled muscle models of Figure 4 (A and B), heated without a
load as in panel E. Saves a page for each muscle that shows it in a browser.

    python muscle_models.py [--final-time SECONDS]
"""

import argparse
import os

import numpy as np
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleUnits,
    SamuelPaperMonocoil,
    SamuelPaperSupercoil,
    SingleMuscleSimSettings,
    muscle_strain,
    muscle_stretching_actuation_simulator,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-time", type=float, default=5.0)
    args = parser.parse_args()

    muscles = [
        SamuelPaperMonocoil(1.0, 1.0, Measured(10, MuscleUnits.mm()), SI()),
        SamuelPaperSupercoil(
            unit_collection=SI(), muscle_length=Measured(10, MuscleUnits.mm())
        ),
    ]
    sim_settings = SingleMuscleSimSettings(
        sim_name="MuscleModel",
        additional_identifier="",
        final_time=args.final_time,
        constrain_settings=SingleMuscleSimSettings.ConstrainSettings("Actuation"),
        forcing_settings=SingleMuscleSimSettings.ForcingSettings(
            force_magnitude=0.0,
            desired_muscle_strain=0.0,
            start_force_direction=np.array([0.0, 0.0, -1.0]),
            end_force_direction=np.array([0.0, 0.0, 1.0]),
            ramp_up_duration=1.0,
        ),
        actuation_settings=SingleMuscleSimSettings.ActuationSettings(
            actuate=True, actuation_duration=0.5 * args.final_time
        ),
        post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
            save_folder=os.path.join(os.getcwd(), "MuscleModels")
        ),
    )
    for muscle in muscles:
        analysis, _ = muscle_stretching_actuation_simulator(muscle, sim_settings)
        strain = muscle_strain(analysis, muscle.geometry.direction)[-1]
        print("{0} strain: {1:.2f} %".format(muscle.name, 100 * strain))
