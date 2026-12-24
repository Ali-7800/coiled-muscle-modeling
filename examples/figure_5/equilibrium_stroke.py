"""
The antagonistic strokes of Figure 5E, from the curves of Figure 5D.

At equilibrium the heated muscle and the passive one carry the same stress, and the
first is shortened as much as the second is stretched. The stroke is therefore where
the passive curve crosses the total curve with the sign of its strain inverted. This
script finds it for the simulated curves and for the measured ones.

    python equilibrium_stroke.py [monocoil|supercoil] [--points N] [--final-time SECONDS]
"""

import os

import numpy as np
from curve_common import parse_arguments, simulate
from matplotlib import pyplot as plt

from coiled_muscle_modeling import MuscleUnits, curve_intersection


def strain_and_stress(curve):
    """The strain (%) and the stress (MPa) of a MuscleCurve, as arrays."""
    curve.x.match_unit_to(MuscleUnits.strain_percent())
    if curve.y_label == "Force":
        curve.class_conversion("Force", "Stress", curve.y)
    curve.y.match_unit_to(MuscleUnits.MPa())
    return np.array(curve.x.value), np.array(curve.y.value)


if __name__ == "__main__":
    args = parse_arguments(__doc__)
    muscle, passive = simulate(args, heated=False)
    _, total = simulate(args, heated=True)

    for name, passive_curve, total_curve, style in [
        ("Simulation", passive, total, "o-"),
        (
            "Experiment",
            muscle.experimental_passive_curve(),
            muscle.experimental_active_curve(),
            "--",
        ),
    ]:
        passive_strain, passive_stress = strain_and_stress(passive_curve)
        total_strain, total_stress = strain_and_stress(total_curve)
        stroke, stress = curve_intersection(
            passive_strain, passive_stress, -total_strain, total_stress
        )
        print("{0}: stroke {1:.2f} %, {2:.2f} MPa".format(name, stroke, stress))
        plt.plot(passive_strain, passive_stress, style, label=name + ", passive")
        plt.plot(-total_strain, total_stress, style, label=name + ", inverted total")
        plt.plot(stroke, stress, "k.", markersize=12)

    plt.xlabel("Strain [%]")
    plt.ylabel("Stress [MPa]")
    plt.xlim(0, 30)
    plt.ylim(0, 3.5)
    plt.legend()
    path = os.path.join(os.getcwd(), "equilibrium_{0}.png".format(args.muscle))
    plt.savefig(path, dpi=300)
    print("Saved " + path)
