import numpy as np
import pytest
from elastica import BaseSystemCollection, Connections, CosseratRod, FreeJoint

from coiled_muscle_modeling import MemoryBlockConnections


class Spring(FreeJoint):
    """Pull the connected nodes together, for one or for several connections."""

    def __init__(self, k, **kwargs):
        super().__init__(k=0.0, nu=0.0)
        self.stiffness = k

    def apply_forces(self, system_one, index_one, system_two, index_two, time=0.0):
        stiffness = np.ravel(self.stiffness)
        for i, (one, two) in enumerate(zip(np.ravel(index_one), np.ravel(index_two))):
            k = stiffness[i % len(stiffness)]
            force = k * (
                system_two.position_collection[:, two]
                - system_one.position_collection[:, one]
            )
            system_one.external_forces[:, one] += force
            system_two.external_forces[:, two] -= force


def simulate(module, pairs):
    class Collection(BaseSystemCollection, module):
        pass

    collection = Collection()
    # Rods of different sizes, so that a wrong block offset is noticed
    rods = [
        CosseratRod.straight_rod(
            n_elements=n,
            start=np.array([float(i), 0.0, 0.0]),
            direction=np.array([0.0, 0.0, 1.0]),
            normal=np.array([1.0, 0.0, 0.0]),
            base_length=1.0,
            base_radius=0.1,
            density=1.0,
            youngs_modulus=1.0,
            shear_modulus=0.4,
        )
        for i, n in enumerate((3, 5, 4))
    ]
    for rod in rods:
        collection.append(rod)
    for k, (first, first_idx, second, second_idx) in enumerate(pairs, start=1):
        collection.connect(rods[first], rods[second], first_idx, second_idx).using(
            Spring, k=float(k)
        )
    collection.finalize()
    collection.synchronize(np.float64(0.0))
    return [rod.external_forces.copy() for rod in rods]


def test_grouped_connections_match_separate_ones():
    pairs = [(0, 1, 1, 2), (1, 5, 2, 0), (0, 3, 2, 4)]
    grouped = simulate(MemoryBlockConnections, pairs)
    separate = simulate(Connections, pairs)
    assert any(np.any(forces != 0) for forces in separate)
    for actual, expected in zip(grouped, separate):
        np.testing.assert_allclose(actual, expected)


def test_negative_index_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        simulate(MemoryBlockConnections, [(0, -1, 1, -1)])
