import numpy as np
from elastica import *
from numba import njit


class EndpointForcesWithStartTime(NoForces):
    """
    This class applies constant forces on the endpoint nodes.

        Attributes
        ----------
        start_force: numpy.ndarray
            1D (dim) array containing data with 'float' type. Force applied to first node of the system.
        end_force: numpy.ndarray
            1D (dim) array containing data with 'float' type. Force applied to last node of the system.
        ramp_up_time: float
            Applied forces are ramped up for ramp up time.
        start_time: float
            Forces are applied after this start time.
        end_time: float
            Forces are applied until this end time.

    """

    def __init__(
        self,
        start_force,
        end_force,
        ramp_up_time,
        ramp_down_time,
        start_time,
        end_time=np.infty,
    ):
        """

        Parameters
        ----------
        start_force: numpy.ndarray
            1D (dim) array containing data with 'float' type.
            Force applied to first node of the system.
        end_force: numpy.ndarray
            1D (dim) array containing data with 'float' type.
            Force applied to last node of the system.
        ramp_up_time: float
            Applied forces are ramped up until ramp up time.
        ramp_down_time: float
            Applied forces are ramped down until ramp down time.
        start_time: float
            Forces are applied after this start time.
        end_time: float
            Forces are applied until this end time.

        """
        super(EndpointForcesWithStartTime, self).__init__()
        self.start_force = start_force
        self.end_force = end_force
        assert ramp_up_time > 0.0
        self.ramp_up_time = ramp_up_time
        self.ramp_down_time = ramp_down_time
        self.start_time = start_time
        self.end_time = end_time

    def apply_forces(self, system: SystemType, time=0.0):
        self.compute_end_point_forces_with_start_time(
            system.external_forces,
            self.start_force,
            self.end_force,
            time,
            self.ramp_up_time,
            self.ramp_down_time,
            self.start_time,
            self.end_time,
        )

    @staticmethod
    @njit(cache=True)
    def compute_end_point_forces_with_start_time(
        external_forces,
        start_force,
        end_force,
        time,
        ramp_up_time,
        ramp_down_time,
        start_time,
        end_time,
    ):
        """
        Compute end point forces that are applied on the rod using numba njit decorator.

        Parameters
        ----------
        external_forces: numpy.ndarray
            2D (dim, blocksize) array containing data with 'float' type. External force vector.
        start_force: numpy.ndarray
            1D (dim) array containing data with 'float' type.
        end_force: numpy.ndarray
            1D (dim) array containing data with 'float' type.
            Force applied to last node of the system.
        time: float
        ramp_up_time: float
            Applied forces are ramped up until ramp up time.
        start_time: float
            Forces are applied after this start time.
        end_time: float
            Forces are applied until this end time.

        Returns
        -------

        """
        if (time > start_time) and (time < end_time):
            factor = min(1.0, (time - start_time) / ramp_up_time)
            external_forces[..., 0] += start_force * factor
            external_forces[..., -1] += end_force * factor
        elif time >= end_time:
            factor = max(0.0, 1 - (time - end_time) / ramp_down_time)
            external_forces[..., 0] += start_force * factor
            external_forces[..., -1] += end_force * factor


class ElementwiseForcesAndTorques(NoForces):
    """ """

    def __init__(self, torques, forces):
        super(ElementwiseForcesAndTorques, self).__init__()
        self.torques = torques
        self.forces = forces

    def apply_forces(self, system, time: np.float64 = 0.0):
        system.external_torques -= self.torques
        system.external_forces -= self.forces


class PointSpring(NoForces):
    """ """

    def __init__(self, k, nu, point, index, *args, **kwargs):
        super(PointSpring, self).__init__()
        self.point = point
        self.k = k
        self.index = index
        self.nu = nu

    def apply_forces(self, system, time: np.float64 = 0.0):
        elastic_force = self.k * (
            self.point - system.position_collection[..., self.index]
        )
        damping_force = -self.nu * (system.velocity_collection[..., self.index])
        system.external_forces[..., self.index] += elastic_force + damping_force

