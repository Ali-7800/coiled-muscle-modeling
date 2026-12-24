"""
Two coiled muscles that hold a rigid beam, which turns about its center when the
first muscle is heated.

    python rigid_beam.py [--final-time SECONDS]
"""

import argparse
import os

import numpy as np
import pyvista as pv
from mesh_pyelastica import GeneralRigidBody
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleUnits,
    ParallelMuscleSimSettings,
    SamuelPaperMonocoil,
    muscle_strain,
    parallel_muscle_contraction_simulation,
)

BEAM_SIZE = np.array([80e-3, 10e-3, 10e-3])
MUSCLE_DISTANCE = 20e-3  # from the center of the beam

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-time", type=float, default=10.0)
    args = parser.parse_args()

    muscles = [
        SamuelPaperMonocoil(1.0, 1.0, Measured(40, MuscleUnits.mm()), SI())
        for _ in range(2)
    ]
    direction = muscles[0].geometry.direction
    normal = muscles[0].geometry.normal

    beam = GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=109.0,
        mesh=pv.Cube(
            x_length=BEAM_SIZE[0], y_length=BEAM_SIZE[1], z_length=BEAM_SIZE[2]
        ).triangulate(),
    )
    top = 0.5 * BEAM_SIZE[2] * direction
    sim_settings = ParallelMuscleSimSettings(
        sim_name="RigidBeam",
        final_time=args.final_time,
        first_muscle_position=top + MUSCLE_DISTANCE * normal,
        second_muscle_position=top - MUSCLE_DISTANCE * normal,
        pivot_position=np.zeros(3),
        actuation_settings=ParallelMuscleSimSettings.ActuationSettings(
            actuate=True, actuation_duration=0.5 * args.final_time
        ),
        post_processing_settings=ParallelMuscleSimSettings.PostProcessingSettings(
            save_folder=os.path.join(os.getcwd(), "RigidBeam")
        ),
    )
    analysis, _, _ = parallel_muscle_contraction_simulation(
        *muscles, beam, sim_settings
    )
    for name, muscle in zip(["Heated", "Passive"], analysis):
        strain = muscle_strain(muscle, direction)[-1]
        print("{0} muscle strain: {1:.2f} %".format(name, 100 * strain))
