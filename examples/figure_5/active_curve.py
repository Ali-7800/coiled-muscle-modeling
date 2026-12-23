"""
The total curves of Figure 5D: strain of a muscle pulled while it is hot.
The figure shows them with the sign of the strain inverted.

    python active_curve.py [monocoil|supercoil] [--points N] [--final-time SECONDS]
"""

from curve_common import parse_arguments, plot_with_measurement, simulate

if __name__ == "__main__":
    args = parse_arguments(__doc__)
    muscle, curve = simulate(args, heated=True)
    plot_with_measurement(
        curve, muscle.experimental_active_curve(), "active_" + args.muscle
    )
