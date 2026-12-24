"""
Pulls a grid of coiled muscles with different coil and fiber radii, all at once, and
saves their strains.

    python geometry_grid.py [--size N] [--final-time SECONDS]
"""

import argparse
import os

import numpy as np
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleUnits,
    SamuelPaperMonocoil,
    SingleMuscleSimSettings,
    grid_muscle_stretching_actuation_simulator,
    muscle_strain,
)

FORCE = 3.5  # N
SPACING = 5e-3  # m

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=5, help="muscles on each side")
    parser.add_argument("--final-time", type=float, default=10.0)
    args = parser.parse_args()

    modifiers = np.linspace(0.75, 1.25, args.size)

    def make_muscle(i, j):
        muscle = SamuelPaperMonocoil(
            coil_radius_modifier=modifiers[i],
            fiber_radius_modifier=modifiers[j],
            muscle_length=Measured(10, MuscleUnits.mm()),
            unit_collection=SI(),
        )
        muscle.geometry.start_position = np.array([i * SPACING, j * SPACING, 0.0])
        # wide coils and thin fibers need more elements
        muscle.sim_settings.n_elem_per_coil = int(
            muscle.sim_settings.n_elem_per_coil
            * max(modifiers[i], 1)
            * max(1 / modifiers[j], 1)
        )
        return muscle

    sim_settings = SingleMuscleSimSettings(
        sim_name="GeometryGrid",
        additional_identifier="",
        final_time=args.final_time,
        constrain_settings=SingleMuscleSimSettings.ConstrainSettings("Isobaric"),
        forcing_settings=SingleMuscleSimSettings.ForcingSettings(
            force_magnitude=FORCE / make_muscle(0, 0).sim_settings.E_scale,
            desired_muscle_strain=1.0,
            start_force_direction=np.array([0.0, 0.0, -1.0]),
            end_force_direction=np.array([0.0, 0.0, 1.0]),
            ramp_up_duration=0.1 * args.final_time,
        ),
        actuation_settings=SingleMuscleSimSettings.ActuationSettings(False, 0.0),
        post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
            save_folder=os.path.join(os.getcwd(), "GeometryGrid")
        ),
    )
    data = grid_muscle_stretching_actuation_simulator(
        make_muscle, args.size, args.size, sim_settings
    )
    strains = np.zeros((args.size, args.size))
    for key, (analysis, _) in data.items():
        strains[key] = muscle_strain(analysis, np.array([0.0, 0.0, 1.0]))[-1]
    print("Strain for each coil radius (rows) and fiber radius (columns):")
    print(np.array2string(strains, precision=4))
    np.savetxt(os.path.join(sim_settings.save_folder, "strains.txt"), strains)
