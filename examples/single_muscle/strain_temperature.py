"""
Strain of an unloaded muscle against its temperature, next to the measurement.

    python strain_temperature.py [monocoil|supercoil] [--points N] [--final-time SECONDS]
"""

import argparse
import os

import numpy as np
from matplotlib import pyplot as plt
from svt import SI, Measured, MiscUnits

from coiled_muscle_modeling import (
    MuscleCurve,
    MuscleFigure,
    MuscleUnits,
    SamuelPaperMonocoil,
    SamuelPaperSupercoil,
    SingleMuscleSimSettings,
    muscle_strain,
    muscle_stretching_actuation_simulator,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "muscle", nargs="?", default="monocoil", choices=["monocoil", "supercoil"]
    )
    parser.add_argument("--points", type=int, default=5, help="number of temperatures")
    parser.add_argument("--final-time", type=float, default=10.0)
    args = parser.parse_args()

    length = Measured(10, MuscleUnits.mm())
    if args.muscle == "monocoil":
        muscle = SamuelPaperMonocoil(1.0, 1.0, length, SI())
    else:
        muscle = SamuelPaperSupercoil(unit_collection=SI(), muscle_length=length)

    sim_settings = SingleMuscleSimSettings(
        sim_name="StrainTemperature",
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
            actuate=True, actuation_duration=0.1 * args.final_time
        ),
        post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
            plot_video=False, povray_viz=False
        ),
    )

    temperatures = np.linspace(
        muscle.sim_settings.actuation_start_temperature,
        muscle.sim_settings.actuation_end_temperature,
        args.points,
    )
    strains = [0.0]
    for temperature in temperatures[1:]:
        muscle.sim_settings.actuation_end_temperature = temperature
        analysis, _ = muscle_stretching_actuation_simulator(muscle, sim_settings)
        strains.append(muscle_strain(analysis, muscle.geometry.direction)[-1])
        print("Temperature: {0:.1f}, strain: {1:.4f}".format(temperature, strains[-1]))

    curve = MuscleCurve(
        Measured(temperatures, SI()["temperature"]),
        Measured(np.array(strains), MuscleUnits.strain_units()),
        muscle.geometry.cross_sectional_area,
        "Simulation",
        "Strain-temperature",
    )
    figure = MuscleFigure(MiscUnits.celsius(), MuscleUnits.strain_percent())
    figure.plotCurve(curve, marker="o")
    figure.plotCurve(muscle.experimental_stran_temp())
    path = os.path.join(os.getcwd(), "strain_temperature_{0}.png".format(args.muscle))
    plt.savefig(path, dpi=300)
    print("Saved " + path)
