__all__ = ["ArtficialMuscleActuation"]
import numpy as np
from numba import njit
from elastica import NoForces
from coiled_muscle_modeling.muscle.muscle_utils import *

class ArtficialMuscleActuation(NoForces):
    """
    This class applies internal forces and torques to actuate a coiled artificial muscle.
    """

    def __init__(
        self,
        start_density,
        start_kappa,
        start_sigma,
        start_radius,
        start_bend_matrix,
        start_shear_matrix,
        start_mass_second_moment_of_inertia,
        start_inv_mass_second_moment_of_inertia,
        actuation_time,
        start_time,
        actuation_coefficient,
        actuation_power,
        start_temperature,
        end_temperature,
        thermal_expansion_coefficient,
    ):
        """

        Parameters
        ----------
        start_density: float
            Initial muscle fiber density
        start_kappa: numpy.ndarray
            3D (dim) array containing data with 'float' type.
            reference bending curvatures
        start_sigma: numpy.ndarray
            3D (dim) array containing data with 'float' type.
            reference shear curvatures
        start_bend_matrix: numpy.ndarray
            2D (dim) array containing data with 'float' type.
            Initial bending matrix.
        start_shear_matrix: numpy.ndarray
            2D (dim) array containing data with 'float' type.
            Initial shear matrix.
        start_mass_second_moment_of_inertia: numpy.ndarray
            2D (dim) array containing data with 'float' type.
            Initial mass second moment of inertia.
        start_inv_mass_second_moment_of_inertia: numpy.ndarray
            2D (dim) array containing data with 'float' type.
            Initial inverse of mass second moment of inertia.
        actuation_time: float
            Time it takes to actuate the muscle
        start_time: float
            Time when actuation starts
        actuation_coefficient: float
            Parameter that is determined using experimental data, phi = 1+actuation_coefficient*(change_in_temperature)^actuation_power
        actuation_power: float
            Parameter that is determined using experimental data, phi = 1+actuation_coefficient*(change_in_temperature)^actuation_power
        start_temperature: float
            Initial temperature of muscle
        end_temperature: float
            End temperature of muscle
        thermal_expansion_coefficient: float
            thermal expansion coefficient for fiber radius

        """
        super(NoForces, self).__init__()
        self.start_kappa = start_kappa
        self.start_sigma = start_sigma
        self.start_radius = start_radius
        self.start_density = start_density
        self.start_bend_matrix = start_bend_matrix
        self.start_shear_matrix = start_shear_matrix
        self.start_mass_second_moment_of_inertia = start_mass_second_moment_of_inertia
        self.start_inv_mass_second_moment_of_inertia = (
            start_inv_mass_second_moment_of_inertia
        )
        self.start_time = start_time

        assert actuation_time > 0.0
        self.actuation_time = actuation_time
        self.actuation_coefficient = actuation_coefficient
        self.actuation_power = actuation_power
        self.end_temperature = end_temperature
        self.start_temperature = start_temperature
        self.thermal_expansion_coefficient = thermal_expansion_coefficient

    def apply_forces(self, system, time=0.0):
        apply_internal_forces_and_torques(
            system.rest_kappa,
            system.rest_sigma,
            system.density,
            system.volume,
            system.lengths,
            system.shear_matrix,
            system.mass_second_moment_of_inertia,
            system.bend_matrix,
            self.start_density,
            self.start_kappa,
            self.start_sigma,
            self.start_radius,
            self.start_shear_matrix,
            self.start_mass_second_moment_of_inertia,
            self.start_inv_mass_second_moment_of_inertia,
            self.start_bend_matrix,
            time,
            self.actuation_time,
            self.start_time,
            self.actuation_coefficient,
            self.actuation_power,
            system.inv_mass_second_moment_of_inertia,
            self.start_temperature,
            self.end_temperature,
            self.thermal_expansion_coefficient,
        )



@njit(cache=True)
def apply_internal_forces_and_torques(
    rest_kappa,
    rest_sigma,
    density,
    volume,
    length,
    shear_matrix,
    mass_second_moment_of_inertia,
    bend_matrix,
    start_density,
    start_kappa,
    start_sigma,
    start_radius,
    start_shear_matrix,
    start_mass_second_moment_of_inertia,
    start_inv_mass_second_moment_of_inertia,
    start_bend_matrix,
    time,
    actuation_time,
    start_time,
    actuation_power,
    actuation_coefficient,
    inv_mass_second_moment_of_inertia,
    start_temperature,
    end_temperature,
    thermal_expansion_coefficient,
):
    """
    Applies internal forces and torques on the rod using numba njit decorator.
    """

    change_in_temperature = min(1.0, max(time - start_time, 0) / actuation_time) * (end_temperature - start_temperature)
    phi = (1+ (actuation_coefficient)*(change_in_temperature) ** actuation_power) #fitting parameter phi
    current_temperature = start_temperature + change_in_temperature
    radius = ((thermal_expansion_coefficient * (current_temperature - start_temperature)) + 1) * start_radius #linear thermal expansion
    beta = radius / start_radius #change in fiber radius modulus
    gamma = 1 / (phi * beta ** 4) #change in Young's modulus
    rest_kappa[:] = phi * start_kappa[:] #update rest_kappa to induce interal torques from actuation
    rest_sigma[:] = (phi* beta**2) * start_sigma[:] #update rest_kappa to induce interal forces from actuation
    volume[:] = np.pi * (radius ** 2) * length[:] #update volume
    density[:] = start_density * ((1 / beta) ** 2) #update density
    shear_matrix[:] = start_shear_matrix * (beta ** 2) * gamma #update shear matrix
    bend_matrix[:] = start_bend_matrix * (beta ** 4) * gamma #update bend matrix
    
    #update mass second moment of inertia
    mass_second_moment_of_inertia[:] = start_mass_second_moment_of_inertia * (beta ** 2)
    inv_mass_second_moment_of_inertia[:] = start_inv_mass_second_moment_of_inertia / (
        beta ** 2
    )
