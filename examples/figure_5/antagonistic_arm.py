"""
The antagonistic arm of Figure 5 (B and E).

A biceps and a triceps muscle hang on the two sides of the elbow of a forearm.
Heating the biceps lifts the forearm, which stretches the triceps, until the two
muscles balance. The stroke is the lift of the biceps attachment over the length of
the muscle.

The biceps has the slack that a muscle keeps after it is loaded once
(post_passive_strain), as in the measured total curves of Figure 5D. Use --slack 0
for a muscle that was never loaded.

    python antagonistic_arm.py [monocoil|supercoil] [--slack STRAIN] [--final-time SECONDS]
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
    SamuelPaperSupercoil,
    parallel_muscle_contraction_simulation,
)

HERE = os.path.dirname(os.path.abspath(__file__))
MM = 1e-3
DIRECTION = np.array([0.0, 0.0, 1.0])  # along the muscles
NORMAL = np.array([1.0, 0.0, 0.0])  # along the forearm


def make_muscles(name):
    """The biceps and the triceps, 40 mm long."""

    def length():
        return Measured(40, MuscleUnits.mm())

    if name == "monocoil":
        return (
            SamuelPaperMonocoil(1.08, 0.92, length(), SI()),
            SamuelPaperMonocoil(1.03, 0.97, length(), SI()),
        )
    return (
        SamuelPaperSupercoil(unit_collection=SI(), muscle_length=length()),
        SamuelPaperSupercoil(unit_collection=SI(), muscle_length=length()),
    )


def make_forearm():
    """The 3D printed forearm, with the center of its bounding box at the origin."""
    mesh = pv.read(os.path.join(HERE, "lower_arm.stl")).scale(MM)
    forearm = GeneralRigidBody(
        position=np.zeros(3), director=np.eye(3), density=1060.0, mesh=mesh  # ABS
    )
    # center of mass (m) and moment of inertia (kg m^2) from the CAD model
    forearm.center_of_mass = np.array([[0.3055], [3.7692], [-0.3851]]) * MM
    forearm.position_collection[:] = forearm.center_of_mass
    inertia = np.diag([1.041e-07, 4.784e-06, 4.711e-06])
    forearm.mass_second_moment_of_inertia[..., 0] = inertia
    forearm.inv_mass_second_moment_of_inertia[..., 0] = np.linalg.inv(inertia)
    return forearm


def on_forearm(distance):
    """A point of the forearm, at a distance (mm) from its middle."""
    return (distance * NORMAL + 0.7 * DIRECTION) * MM


def simulate_arm(name, final_time=10.0, heating_time=7.0, slack=None, save_folder=None):
    """Returns the recorded data and the stroke of the biceps at each saved time."""
    biceps, triceps = make_muscles(name)
    if slack is None:
        slack = biceps.post_passive_strain
    sim_settings = ParallelMuscleSimSettings(
        sim_name="AntagonisticArm",
        final_time=final_time,
        first_muscle_position=on_forearm(15),
        pivot_position=on_forearm(30),
        second_muscle_position=on_forearm(45),
        actuation_settings=ParallelMuscleSimSettings.ActuationSettings(
            actuate=True, actuation_duration=heating_time
        ),
        post_processing_settings=ParallelMuscleSimSettings.PostProcessingSettings(
            save_folder=save_folder or "",
            plot_video=save_folder is not None,
            povray_viz=save_folder is not None,
        ),
        first_muscle_slack=slack,
    )
    data = parallel_muscle_contraction_simulation(
        biceps, triceps, make_forearm(), sim_settings
    )

    # height of the biceps attachment, which moves with the forearm
    forearm = data[2]
    position = np.array(forearm["position"])[..., 0]
    directors = np.array(forearm["directors"])[..., 0]
    vector = directors[0] @ (on_forearm(15) - position[0])
    height = (position + np.einsum("tji,j->ti", directors, vector)) @ DIRECTION
    stroke = (height - height[0]) / biceps.geometry.muscle_length
    return data, stroke


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "muscle", nargs="?", default="supercoil", choices=["monocoil", "supercoil"]
    )
    parser.add_argument("--slack", type=float, default=None)
    parser.add_argument("--final-time", type=float, default=10.0)
    args = parser.parse_args()

    _, stroke = simulate_arm(
        args.muscle,
        final_time=args.final_time,
        heating_time=0.7 * args.final_time,
        slack=args.slack,
        save_folder=os.path.join(os.getcwd(), "AntagonisticArm", args.muscle),
    )
    print("Stroke: {0:.2f} %".format(100 * stroke[-1]))
