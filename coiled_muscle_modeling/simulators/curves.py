"""Force-strain curves simulated with the single-muscle simulators."""

import numpy as np
from svt import SI, Measured

from coiled_muscle_modeling.muscle import MuscleUnits
from coiled_muscle_modeling.post_processing import (
    MuscleCurve,
    muscle_force,
    muscle_strain,
)
from coiled_muscle_modeling.simulators.single_muscle_simulator import (
    muscle_stretching_actuation_simulator,
)


def simulate_isobaric_curve(
    muscle_base,
    sim_settings,
    forces,
    name,
    strain_offset=0.0,
    cross_sectional_area=None,
    simulator=muscle_stretching_actuation_simulator,
):
    """
    Pulls the muscle with each force (N) and measures its final strain.

    The test type of the settings must be "Isobaric". `strain_offset` is added to
    the measured strains, for a muscle that crept before the test. The stress is the
    force over `cross_sectional_area`, by default the one of the muscle's fibers.
    """
    if sim_settings.constrain_settings.test_type != "Isobaric":
        raise ValueError("the test type must be Isobaric")
    direction = muscle_base.geometry.direction
    strains = []
    for force in forces:
        sim_settings.forcing_settings.force_magnitude = force / (
            muscle_base.geometry.n_rods * muscle_base.sim_settings.E_scale
        )
        analysis, _ = simulator(muscle_base, sim_settings)
        strains.append(muscle_strain(analysis, direction)[-1] + strain_offset)
        print("Force: {0:.3f} N, strain: {1:.4f}".format(force, strains[-1]))
    return make_curve(muscle_base, strains, forces, name, cross_sectional_area)


def simulate_isometric_curve(
    muscle_base,
    sim_settings,
    strains,
    name,
    simulator=muscle_stretching_actuation_simulator,
):
    """
    Stretches the muscle to each strain, holds it, and measures its final force.

    The test type of the settings must be "Isometric", and their force must be
    large enough to reach the strains.
    """
    if sim_settings.constrain_settings.test_type != "Isometric":
        raise ValueError("the test type must be Isometric")
    geometry = muscle_base.geometry
    forces = []
    for strain in strains:
        sim_settings.forcing_settings.desired_muscle_strain = strain
        analysis, _ = simulator(muscle_base, sim_settings)
        forces.append(
            muscle_force(
                analysis, geometry.direction, muscle_base.sim_settings.E_scale
            )[-1]
        )
        print("Strain: {0:.4f}, force: {1:.3f} N".format(strain, forces[-1]))
    return make_curve(muscle_base, strains, forces, name)


def make_curve(muscle_base, strains, forces, name, cross_sectional_area=None):
    if cross_sectional_area is None:
        cross_sectional_area = muscle_base.geometry.cross_sectional_area
    return MuscleCurve(
        Measured(np.array(strains), MuscleUnits.strain_units()),
        Measured(np.array(forces), SI.N()),
        cross_sectional_area,
        "Simulation",
        name,
    )
