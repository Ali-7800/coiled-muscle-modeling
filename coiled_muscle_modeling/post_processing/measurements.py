"""Quantities measured from the data that the simulators return."""

import numpy as np


def centerline(analysis_dict_list):
    """Mean position of the fibers of a muscle, with shape (time, 3, node)."""
    return np.mean([fiber["position"] for fiber in analysis_dict_list], axis=0)


def muscle_length(analysis_dict_list, direction):
    """End-to-end length of a muscle along `direction` at each saved time."""
    position = centerline(analysis_dict_list)
    return (position[..., -1] - position[..., 0]) @ direction


def muscle_strain(analysis_dict_list, direction):
    """Change of the length over the initial length at each saved time."""
    length = muscle_length(analysis_dict_list, direction)
    return length / length[0] - 1


def muscle_force(analysis_dict_list, direction, E_scale):
    """
    Force that the muscle carries at its middle at each saved time, positive in
    tension. The factor E_scale of the simulation settings gives the real force.
    """
    force = np.sum([fiber["internal_force"] for fiber in analysis_dict_list], axis=0)
    # the internal force of a node is the difference between its two elements
    middle = force.shape[-1] // 2
    return E_scale * np.sum(force[..., :middle], axis=-1) @ direction


def curve_intersection(rising_x, rising_y, falling_x, falling_y):
    """
    The point (x, y) where a rising and a falling curve cross, with straight lines
    between their points.
    """
    rising = np.argsort(rising_x)
    falling = np.argsort(falling_x)
    rising_x, rising_y = np.asarray(rising_x)[rising], np.asarray(rising_y)[rising]
    falling_x, falling_y = (
        np.asarray(falling_x)[falling],
        np.asarray(falling_y)[falling],
    )

    # the difference is linear between the points of the two curves
    x = np.union1d(rising_x, falling_x)
    x = x[
        (x >= max(rising_x[0], falling_x[0])) & (x <= min(rising_x[-1], falling_x[-1]))
    ]
    difference = np.interp(x, rising_x, rising_y) - np.interp(x, falling_x, falling_y)
    crossing = np.flatnonzero((difference[:-1] <= 0) & (difference[1:] > 0))
    if len(crossing) == 0:
        raise ValueError("the curves do not cross")
    i = crossing[0]
    fraction = -difference[i] / (difference[i + 1] - difference[i])
    x = x[i] + fraction * (x[i + 1] - x[i])
    return x, np.interp(x, rising_x, rising_y)
