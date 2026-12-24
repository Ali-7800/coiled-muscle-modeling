"""The parts that passive_curve.py and active_curve.py share."""

import argparse
import os

import numpy as np
from matplotlib import pyplot as plt
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleFigure,
    MuscleUnits,
    SamuelPaperMonocoil,
    SamuelPaperSupercoil,
    SingleMuscleSimSettings,
    simulate_isobaric_curve,
)


def parse_arguments(description):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "muscle", nargs="?", default="monocoil", choices=["monocoil", "supercoil"]
    )
    parser.add_argument("--points", type=int, default=6, help="number of forces")
    parser.add_argument("--final-time", type=float, default=10.0)
    return parser.parse_args()


def make_muscle(name, heated):
    """
    A muscle of the paper, 10 mm long. The heated coiled muscle has a wider coil and a
    thinner fiber (8 %), like the biceps of the antagonistic arm. With the nominal
    radii, the coiled stroke in equilibrium_stroke.py is 8.1 % instead of 7.7 %.
    """
    length = Measured(10, MuscleUnits.mm())
    if name == "monocoil":
        coil, fiber = (1.08, 0.92) if heated else (1.0, 1.0)
        return SamuelPaperMonocoil(coil, fiber, length, SI())
    return SamuelPaperSupercoil(unit_collection=SI(), muscle_length=length)


def simulate(args, heated):
    muscle = make_muscle(args.muscle, heated)
    sim_settings = SingleMuscleSimSettings(
        sim_name="ActiveCurve" if heated else "PassiveCurve",
        additional_identifier="",
        final_time=args.final_time,
        constrain_settings=SingleMuscleSimSettings.ConstrainSettings("Isobaric"),
        forcing_settings=SingleMuscleSimSettings.ForcingSettings(
            force_magnitude=0.0,  # set for each point of the curve
            desired_muscle_strain=1.0,
            start_force_direction=np.array([0.0, 0.0, -1.0]),
            end_force_direction=np.array([0.0, 0.0, 1.0]),
            ramp_up_duration=0.1 * args.final_time,
        ),
        actuation_settings=SingleMuscleSimSettings.ActuationSettings(
            actuate=heated, actuation_duration=0.1 * args.final_time
        ),
        post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
            plot_video=False, povray_viz=False
        ),
    )
    if heated:
        largest_force = muscle.active_force_experimental[-1]
        # the measurement follows a passive one, which leaves the muscle longer
        strain_offset = muscle.post_passive_strain
    else:
        largest_force = muscle.passive_force_experimental[-1]
        strain_offset = 0.0
    curve = simulate_isobaric_curve(
        muscle,
        sim_settings,
        forces=np.linspace(0, largest_force, args.points),
        name="Total" if heated else "Passive",
        strain_offset=strain_offset,
        # the same nominal area as the measurements, so equal stress is equal force
        cross_sectional_area=muscle.experimental_passive_curve().cross_sectional_area,
    )
    return muscle, curve


def plot_with_measurement(curve, measured_curve, file_name):
    figure = MuscleFigure(MuscleUnits.strain_percent(), MuscleUnits.MPa())
    figure.plotCurve(curve, marker="o")
    figure.plotCurve(measured_curve)
    path = os.path.join(os.getcwd(), file_name + ".png")
    plt.savefig(path, dpi=300)
    print("Saved " + path)
