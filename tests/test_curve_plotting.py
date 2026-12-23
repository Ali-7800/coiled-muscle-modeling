import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from svt import SI, Measured, MiscUnits

from coiled_muscle_modeling import (
    MuscleCurve,
    MuscleFigure,
    MuscleUnits,
    SamuelPaperMonocoil,
    SamuelPaperSupercoil,
)


@pytest.fixture
def curve():
    return MuscleCurve(
        Measured(np.array([0.0, 0.1, 0.2]), MuscleUnits.strain_units()),
        Measured(np.array([0.0, 1.0, 2.0]), SI.N()),
        Measured(5e-7, SI.m() ** 2),
        "Simulation",
        "Passive",
    )


def test_force_curve_is_plotted_as_stress(curve, tmp_path):
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(), y_unit=MuscleUnits.MPa())
    figure.plotCurve(curve, marker="o")

    (line,) = figure.axes.get_lines()
    np.testing.assert_allclose(line.get_xdata(), [0.0, 0.1, 0.2])
    np.testing.assert_allclose(line.get_ydata(), [0.0, 2.0, 4.0])  # MPa
    figure.save_image(str(tmp_path / "curve.png"))


def test_curve_survives_saving(curve, tmp_path):
    curve.save_to("curve", str(tmp_path) + "/")
    loaded = MuscleCurve.load(str(tmp_path / "curve.dat"))
    np.testing.assert_allclose(loaded.y.value, curve.y.value)
    assert loaded.name == "Passive"


@pytest.mark.parametrize("muscle", [SamuelPaperMonocoil, SamuelPaperSupercoil])
@pytest.mark.parametrize("state", ["passive", "active"])
def test_paper_data_is_plotted_as_strain(muscle, state):
    curve = getattr(muscle, "experimental_{0}_curve".format(state))()
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(), y_unit=MuscleUnits.MPa())
    figure.plotCurve(curve)

    (line,) = figure.axes.get_lines()
    # The paper covers strains up to 30 %, and contractions of about 25 %
    assert 0.1 < line.get_xdata().max() < 0.4
    assert -0.3 < line.get_xdata().min() < 0.01
    assert 1 < line.get_ydata().max() < 30


@pytest.mark.parametrize(
    "muscle, contraction",
    [(SamuelPaperMonocoil, 0.3506), (SamuelPaperSupercoil, 0.2050)],
)
def test_strain_temperature_data_is_plotted(muscle, contraction):
    figure = MuscleFigure(x_unit=MiscUnits.celsius(), y_unit=MuscleUnits.strain_units())
    figure.plotCurve(muscle.experimental_stran_temp())

    (line,) = figure.axes.get_lines()
    assert 20 < line.get_xdata().min() < 30
    assert 140 < line.get_xdata().max() < 145
    assert line.get_ydata().min() == pytest.approx(-contraction, abs=1e-4)


@pytest.mark.parametrize("muscle", [SamuelPaperMonocoil, SamuelPaperSupercoil])
@pytest.mark.parametrize("state", ["passive", "active"])
def test_repeated_measurements_are_loaded_in_order(muscle, state):
    curves = getattr(muscle, "experimental_{0}_list".format(state))()
    assert [curve.name for curve in curves] == [
        "{0} {1}".format(state.capitalize(), i) for i in range(1, 11)
    ]
    figure = MuscleFigure(x_unit=MuscleUnits.strain_units(), y_unit=SI.N())
    for curve in curves:
        figure.plotCurve(curve)
    for line in figure.axes.get_lines():
        assert 0.1 < line.get_xdata().max() < 0.4
        assert 1 < line.get_ydata().max() < 10  # N
