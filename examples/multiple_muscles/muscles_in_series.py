"""
Two supercoiled muscles joined end to end. Both are stretched, their outer ends are
fixed, and the first one is heated, which stretches the second one.

    python muscles_in_series.py [--final-time SECONDS]
"""

import argparse
import os

import numpy as np
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleUnits,
    SamuelPaperSupercoil,
    SeriesMuscleSimSettings,
    muscle_strain,
    series_muscle_contraction_simulation,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-time", type=float, default=20.0)
    args = parser.parse_args()

    muscles = [
        SamuelPaperSupercoil(
            unit_collection=SI(), muscle_length=Measured(40, MuscleUnits.mm())
        )
        for _ in range(2)
    ]
    stretching_force = 3.0  # N
    sim_settings = SeriesMuscleSimSettings(
        sim_name="MusclesInSeries",
        final_time=args.final_time,
        muscle_strain=0.14,
        stretching_force=stretching_force
        / (muscles[0].geometry.n_rods * muscles[0].sim_settings.E_scale),
        actuation_settings=SeriesMuscleSimSettings.ActuationSettings(
            actuate=True,
            actuation_duration=0.05 * args.final_time,
            actuation_start_time=0.3 * args.final_time,
        ),
        post_processing_settings=SeriesMuscleSimSettings.PostProcessingSettings(
            save_folder=os.path.join(os.getcwd(), "MusclesInSeries")
        ),
    )
    analysis, _ = series_muscle_contraction_simulation(*muscles, sim_settings)
    for name, muscle in zip(["Heated", "Passive"], analysis):
        strain = muscle_strain(muscle, np.array([0.0, 0.0, 1.0]))[-1]
        print("{0} muscle strain: {1:.2f} %".format(name, 100 * strain))
