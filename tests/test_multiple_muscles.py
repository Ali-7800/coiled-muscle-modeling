import numpy as np
import pytest
import pyvista as pv
from mesh_pyelastica import GeneralRigidBody
from svt import SI, Measured, Scene

from coiled_muscle_modeling import (
    curve_intersection,
    MuscleMeshRigidBodyFreeJoint,
    MuscleUnits,
    ParallelMuscleSimSettings,
    SamuelPaperMonocoil,
    SeriesMuscleSimSettings,
    grid_muscle_stretching_actuation_simulator,
    muscle_force,
    muscle_strain,
    muscle_stretching_actuation_simulator,
    parallel_muscle_contraction_simulation,
    series_muscle_contraction_simulation,
)
from tests.test_single_muscle import make_muscle, make_settings

UP = np.array([0.0, 0.0, 1.0])


def make_beam():
    return GeneralRigidBody(
        position=np.zeros(3),
        director=np.eye(3),
        density=109.0,
        mesh=pv.Cube(x_length=40e-3, y_length=10e-3, z_length=10e-3).triangulate(),
    )


def run_beam(muscle, folder, final_time, heated_side=1, actuate=True, render=False):
    top = np.array([0.0, 0.0, 5e-3])
    side = np.array([heated_side * 10e-3, 0.0, 0.0])
    settings = ParallelMuscleSimSettings(
        sim_name="test",
        final_time=final_time,
        first_muscle_position=top + side,
        second_muscle_position=top - side,
        pivot_position=np.zeros(3),
        actuation_settings=ParallelMuscleSimSettings.ActuationSettings(
            actuate, final_time / 2
        ),
        post_processing_settings=ParallelMuscleSimSettings.PostProcessingSettings(
            rendering_fps=50, plot_video=render, povray_viz=render, save_folder=folder
        ),
    )
    return parallel_muscle_contraction_simulation(muscle, muscle, make_beam(), settings)


def tilt(beam):
    """Angle of the beam at each saved time, positive when its +x side is lower."""
    directors = np.array(beam["directors"])[..., 0]
    return np.arctan2(-directors[:, 0, 2], directors[:, 0, 0])


def test_heated_muscle_turns_the_beam_and_stretches_the_other(tmp_path):
    muscle = make_muscle("monocoil")
    heated, _, heated_beam = run_beam(muscle, str(tmp_path), final_time=0.4)
    cold, _, cold_beam = run_beam(muscle, str(tmp_path), 0.4, actuate=False)

    def change(i):
        return muscle_strain(heated[i], UP)[-1] - muscle_strain(cold[i], UP)[-1]

    assert change(0) < -0.01
    assert change(1) > 0.01
    assert tilt(heated_beam)[-1] < tilt(cold_beam)[-1] - 0.01
    # the caller's muscle is not moved
    np.testing.assert_array_equal(muscle.geometry.start_position, np.zeros(3))
    # the pivot is at the center of the beam, which does not move
    assert np.max(np.abs(heated_beam["position"])) < 1e-3


def test_beam_turns_towards_the_heated_side(tmp_path):
    muscle = make_muscle("monocoil")
    _, _, cold = run_beam(muscle, str(tmp_path), 0.3, actuate=False)
    _, _, right = run_beam(muscle, str(tmp_path), 0.3, heated_side=1)
    _, _, left = run_beam(muscle, str(tmp_path), 0.3, heated_side=-1)
    turn_right = tilt(right)[-1] - tilt(cold)[-1]
    turn_left = tilt(left)[-1] - tilt(cold)[-1]
    assert turn_right < 0
    assert turn_left == pytest.approx(-turn_right, rel=0.1)


def test_beam_rendering_is_saved(tmp_path):
    muscle = make_muscle("supercoil")
    run_beam(muscle, str(tmp_path), final_time=0.04, render=True)
    assert len(list(tmp_path.glob("*.html"))) == 1
    (scene_file,) = tmp_path.glob("*.gz")
    assert len(Scene.load(str(scene_file)).objects) == 7


def test_joint_scales_only_the_force_on_the_muscle():
    class Rod:
        position_collection = np.array([[0.1, 0.0], [0.0, 0.0], [0.2, 0.0]])
        velocity_collection = np.zeros((3, 2))
        external_forces = np.zeros((3, 2))

    beam = make_beam()
    # turned by 90 degrees about y, so the body x axis points along -z
    beam.director_collection[..., 0] = np.array(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    joint = MuscleMeshRigidBodyFreeJoint(
        k=10.0, nu=0.0, vector_to_point_from_CoM=np.array([0.1, 0.0, 0.0]), E_scale=1e3
    )
    joint.apply_forces(
        system_one=Rod, index_one=0, system_two=beam, index_two=0, time=0.0
    )
    pull_on_beam = 10.0 * (np.array([0.1, 0.0, 0.2]) - np.array([0.0, 0.0, -0.1]))
    np.testing.assert_allclose(beam.external_forces[:, 0], pull_on_beam)
    np.testing.assert_allclose(Rod.external_forces[:, 0], -pull_on_beam / 1e3)
    np.testing.assert_allclose(Rod.external_forces[:, 1], 0.0)
    torque = np.cross([0.0, 0.0, -0.1], pull_on_beam)
    np.testing.assert_allclose(
        beam.external_torques[:, 0], beam.director_collection[..., 0] @ torque
    )


def run_series(folder, strain, final_time, actuate):
    muscle = make_muscle("monocoil")
    settings = SeriesMuscleSimSettings(
        sim_name="test",
        final_time=final_time,
        muscle_strain=strain,
        stretching_force=3.0 / muscle.sim_settings.E_scale,
        actuation_settings=SeriesMuscleSimSettings.ActuationSettings(
            actuate, final_time / 2
        ),
        post_processing_settings=SeriesMuscleSimSettings.PostProcessingSettings(
            rendering_fps=50, plot_video=False, povray_viz=False, save_folder=folder
        ),
    )
    return series_muscle_contraction_simulation(muscle, muscle, settings)[0]


def test_series_heated_muscle_stretches_the_other(tmp_path):
    first, second = run_series(str(tmp_path), 0.0, 0.4, actuate=True)
    strains = [muscle_strain(muscle, UP)[-1] for muscle in (first, second)]
    assert strains[0] < -0.01
    # the outer ends are fixed, so the passive one follows
    assert strains[1] == pytest.approx(-strains[0], abs=5e-3)


def test_series_muscles_are_stretched_and_held(tmp_path):
    analysis = run_series(str(tmp_path), 0.05, 1.5, actuate=False)
    for muscle in analysis:
        strain = muscle_strain(muscle, UP)
        # the abrupt pull stretches the muscles a little too far
        assert 0.05 < strain[-1] < 0.1
        assert strain[-1] == pytest.approx(strain[len(strain) // 2], abs=2e-3)


def test_grid_matches_single_muscles(tmp_path):
    def make(i, j):
        muscle = SamuelPaperMonocoil(
            1.0 + 0.1 * i, 1.0 - 0.1 * j, Measured(10, MuscleUnits.mm()), SI()
        )
        muscle.geometry.start_position = np.array([5e-3 * i, 5e-3 * j, 0.0])
        return muscle

    settings = make_settings(make(0, 0), tmp_path)
    data = grid_muscle_stretching_actuation_simulator(make, 2, 2, settings)
    assert set(data) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for key, (analysis, _) in data.items():
        single, _ = muscle_stretching_actuation_simulator(make(*key), settings)
        np.testing.assert_allclose(
            analysis[0]["position"][-1], single[0]["position"][-1], atol=1e-9
        )


def test_measured_strain_and_force():
    def fiber(*lengths):
        return {
            "position": [np.outer(UP, np.linspace(0, length, 5)) for length in lengths],
            # the first half of the nodes balances a tension of 2
            "internal_force": [
                np.outer(UP, [2.0, 0.0, 0.0, 0.0, -2.0]) for _ in lengths
            ],
        }

    muscle = [fiber(1.0, 1.2), fiber(1.0, 1.4)]
    np.testing.assert_allclose(muscle_strain(muscle, UP), [0.0, 0.3])
    np.testing.assert_allclose(muscle_force(muscle, UP, E_scale=10.0), 40.0)


def test_curve_intersection():
    # y = x and y = 3 - 2 x, the second one given backwards
    x, y = curve_intersection([0, 2], [0, 2], [1.5, 0.5, 0], [0, 2, 3])
    assert (x, y) == (pytest.approx(1.0), pytest.approx(1.0))
    with pytest.raises(ValueError):
        curve_intersection([0, 1], [0, 1], [0, 1], [5, 4])
