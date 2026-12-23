"""
Pulls a muscle with a slowly growing force and plots its stress against its strain.

    python tensile_test.py [monocoil|supercoil] [--force NEWTONS] [--final-time SECONDS]
"""

import argparse
import os

from matplotlib import pyplot as plt
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleFigure,
    MuscleUnits,
    SamuelPaperMonocoil,
    SamuelPaperSupercoil,
    SingleMuscleSimSettings,
    muscle_force,
    muscle_strain,
    muscle_stretching_actuation_simulator,
)
from coiled_muscle_modeling.simulators.curves import make_curve

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "muscle", nargs="?", default="supercoil", choices=["monocoil", "supercoil"]
    )
    parser.add_argument("--force", type=float, default=3.0)
    parser.add_argument("--final-time", type=float, default=10.0)
    args = parser.parse_args()

    length = Measured(10, MuscleUnits.mm())
    if args.muscle == "monocoil":
        muscle = SamuelPaperMonocoil(1.0, 1.0, length, SI())
    else:
        muscle = SamuelPaperSupercoil(unit_collection=SI(), muscle_length=length)
    E_scale = muscle.sim_settings.E_scale
    direction = muscle.geometry.direction

    sim_settings = SingleMuscleSimSettings(
        sim_name="TensileTest",
        additional_identifier="",
        final_time=args.final_time,
        constrain_settings=SingleMuscleSimSettings.ConstrainSettings("Isobaric"),
        forcing_settings=SingleMuscleSimSettings.ForcingSettings(
            force_magnitude=args.force / (muscle.geometry.n_rods * E_scale),
            desired_muscle_strain=1.0,
            start_force_direction=-direction,
            end_force_direction=direction,
            ramp_up_duration=args.final_time,
        ),
        actuation_settings=SingleMuscleSimSettings.ActuationSettings(False, 0.0),
        post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
            save_folder=os.path.join(os.getcwd(), "TensileTest")
        ),
    )
    analysis, _ = muscle_stretching_actuation_simulator(muscle, sim_settings)

    curve = make_curve(
        muscle,
        muscle_strain(analysis, direction),
        muscle_force(analysis, direction, E_scale),
        "Tensile test",
    )
    figure = MuscleFigure(MuscleUnits.strain_percent(), MuscleUnits.MPa())
    figure.plotCurve(curve)
    path = os.path.join(os.getcwd(), "tensile_test_{0}.png".format(args.muscle))
    plt.savefig(path, dpi=300)
    print("Saved " + path)
