import numpy as np
import pytest
from svt import SI, Measured, Scene

from coiled_muscle_modeling import (
    MuscleUnits,
    SamuelPaperMonocoil,
    SamuelPaperSupercoil,
    SingleMuscleMulticycleSimSettings,
    SingleMuscleSimSettings,
    muscle_stretching_actuation_simulator,
    muscle_stretching_actuation_simulator_multicycle,
)

FINAL_TIME = 0.04


def make_muscle(name):
    length = Measured(10, MuscleUnits.mm())
    if name == "monocoil":
        return SamuelPaperMonocoil(1.0, 1.0, length, SI())
    return SamuelPaperSupercoil(muscle_length=length, unit_collection=SI())


def make_settings(muscle, folder, cls=SingleMuscleSimSettings, **options):
    actuate = options.get("actuate", False)
    forcing = dict(
        force_magnitude=3.0 / (muscle.geometry.n_rods * muscle.sim_settings.E_scale),
        desired_muscle_strain=0.0 if actuate else 1.0,
        start_force_direction=np.array([0.0, 0.0, -1.0]),
        end_force_direction=np.array([0.0, 0.0, 1.0]),
        ramp_up_duration=FINAL_TIME / 2,
        **options.get("forcing", {}),
    )
    return cls(
        sim_name="test",
        additional_identifier="",
        final_time=FINAL_TIME,
        constrain_settings=cls.ConstrainSettings(options.get("test_type", "Isobaric")),
        forcing_settings=cls.ForcingSettings(**forcing),
        actuation_settings=cls.ActuationSettings(actuate, FINAL_TIME / 2),
        post_processing_settings=cls.PostProcessingSettings(
            rendering_fps=100,
            plot_video=options.get("render", False),
            povray_viz=options.get("render", False),
            save_folder=str(folder),
        ),
    )


def elongation(analysis):
    """Change of the end-to-end length over the simulation, in m."""
    position = np.mean([np.array(rod["position"]) for rod in analysis], axis=0)
    length = position[:, 2, -1] - position[:, 2, 0]
    return length[-1] - length[0]


# The expected values were computed with PyElastica 0.3.2 and the interface that
# this package used before it moved to PyElastica 1.0.
@pytest.mark.parametrize(
    "name, expected", [("monocoil", 2.346172256e-4), ("supercoil", 1.971485132e-4)]
)
def test_stretching_matches_pyelastica_0_3(name, expected, tmp_path):
    muscle = make_muscle(name)
    analysis, _ = muscle_stretching_actuation_simulator(
        muscle, make_settings(muscle, tmp_path)
    )
    assert elongation(analysis) == pytest.approx(expected, rel=1e-5)


def test_isometric_actuation_builds_up_force(tmp_path):
    muscle = make_muscle("monocoil")
    analysis, _ = muscle_stretching_actuation_simulator(
        muscle, make_settings(muscle, tmp_path, actuate=True, test_type="Isometric")
    )
    force = np.array(analysis[0]["internal_force"])[-1, 2, 0]
    assert force == pytest.approx(1.915662786e-6, rel=1e-5)


def test_one_long_cycle_matches_the_single_cycle_simulator(tmp_path):
    muscle = make_muscle("monocoil")
    single, _ = muscle_stretching_actuation_simulator(
        muscle, make_settings(muscle, tmp_path)
    )
    cycled, _ = muscle_stretching_actuation_simulator_multicycle(
        muscle,
        make_settings(
            muscle,
            tmp_path,
            cls=SingleMuscleMulticycleSimSettings,
            forcing=dict(
                n_cycles=1,
                rest_duration=1.0,
                force_mag_func=lambda cycle, force: force,
                forcing_duration_func=lambda cycle: 1.0,
            ),
        ),
    )
    np.testing.assert_allclose(
        np.array(cycled[0]["position"]), np.array(single[0]["position"])
    )


def test_rendering_is_saved(tmp_path):
    muscle = make_muscle("supercoil")
    muscle_stretching_actuation_simulator(
        muscle, make_settings(muscle, tmp_path, render=True)
    )
    (page,) = tmp_path.glob("*.html")
    assert page.stat().st_size > 0
    (scene_file,) = tmp_path.glob("*.gz")
    assert len(Scene.load(str(scene_file)).objects) == 3
