"""
Passive curve of a supercoiled muscle that is first pulled and released a few times.

    python passive_curve_after_cycling.py [--cycles N] [--points N] [--cycle-time SECONDS]
"""

import argparse
import os

import numpy as np
from matplotlib import pyplot as plt
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleFigure,
    MuscleUnits,
    SamuelPaperSupercoil,
    SingleMuscleMulticycleSimSettings,
    muscle_stretching_actuation_simulator_multicycle,
    simulate_isobaric_curve,
)

CONDITIONING_FORCE = 50.0  # N

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cycles", type=int, default=4, help="the last one is the test"
    )
    parser.add_argument("--points", type=int, default=4, help="number of forces")
    parser.add_argument("--cycle-time", type=float, default=10.0)
    args = parser.parse_args()

    muscle = SamuelPaperSupercoil(
        unit_collection=SI(), muscle_length=Measured(10, MuscleUnits.mm())
    )
    conditioning_force = CONDITIONING_FORCE / (
        muscle.geometry.n_rods * muscle.sim_settings.E_scale
    )

    sim_settings = SingleMuscleMulticycleSimSettings(
        sim_name="PassiveCurveAfterCycling",
        additional_identifier="{0}_cycles".format(args.cycles),
        # each cycle but the last is followed by a rest of the same duration
        final_time=(2 * args.cycles - 1) * args.cycle_time,
        constrain_settings=SingleMuscleMulticycleSimSettings.ConstrainSettings(
            "Isobaric"
        ),
        forcing_settings=SingleMuscleMulticycleSimSettings.ForcingSettings(
            force_magnitude=0.0,  # set for each point of the curve
            desired_muscle_strain=1.0,
            start_force_direction=np.array([0.0, 0.0, -1.0]),
            end_force_direction=np.array([0.0, 0.0, 1.0]),
            ramp_up_duration=0.1 * args.cycle_time,
            n_cycles=args.cycles,
            rest_duration=args.cycle_time,
            force_mag_func=lambda cycle, force: (
                force if cycle == args.cycles - 1 else conditioning_force
            ),
            forcing_duration_func=lambda cycle: args.cycle_time,
        ),
        actuation_settings=SingleMuscleMulticycleSimSettings.ActuationSettings(
            False, 0.0
        ),
        post_processing_settings=SingleMuscleMulticycleSimSettings.PostProcessingSettings(
            plot_video=False, povray_viz=False
        ),
    )
    curve = simulate_isobaric_curve(
        muscle,
        sim_settings,
        forces=np.linspace(0, muscle.passive_force_experimental[-1], args.points + 1)[
            1:
        ],
        name="Passive",
        simulator=muscle_stretching_actuation_simulator_multicycle,
    )
    figure = MuscleFigure(MuscleUnits.strain_percent(), MuscleUnits.MPa())
    figure.plotCurve(curve, marker="o")
    figure.plotCurve(muscle.experimental_passive_curve())
    path = os.path.join(os.getcwd(), "passive_curve_after_cycling.png")
    plt.savefig(path, dpi=300)
    print("Saved " + path)
