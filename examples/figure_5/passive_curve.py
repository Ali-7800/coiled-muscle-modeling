"""
The passive curves of Figure 5D: strain of a muscle pulled at room temperature.

    python passive_curve.py [monocoil|supercoil] [--points N] [--final-time SECONDS]
"""

from curve_common import parse_arguments, plot_with_measurement, simulate

if __name__ == "__main__":
    args = parse_arguments(__doc__)
    muscle, curve = simulate(args, heated=False)
    plot_with_measurement(
        curve, muscle.experimental_passive_curve(), "passive_" + args.muscle
    )
