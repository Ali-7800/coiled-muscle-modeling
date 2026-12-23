__doc__ = """
MemoryBlockConnections
----------------------
Provides the connections interface to connect rods and rigid bodies. Unlike
PyElastica's Connections class, this class groups connections of the same type
and applies each group with a single call on the memory blocks. It is faster
when there are many connections, but the connection class must accept its
indices as arrays and its keyword arguments as lists with one entry per
connection.
"""

import functools
from collections import defaultdict

import numpy as np
from elastica.modules.connections import Connections


class MemoryBlockConnections(Connections):
    """
    Drop-in replacement for PyElastica's Connections module.

    Connections between systems that are both stored in memory blocks, such as
    Cosserat rods, are grouped by connection class and by the blocks that they
    act on. A connection with a system that is not in a memory block, such as a
    mesh rigid body, is applied by itself, as Connections does.
    """

    def _finalize_connections(self):
        blocks = [
            system
            for system in self.final_systems()
            if hasattr(system, "start_idx_in_rod_nodes")
        ]
        # system index -> (block, position of the system in the block)
        location = {
            int(system_idx): (block, position)
            for block in blocks
            for position, system_idx in enumerate(block.system_idx_list)
        }

        groups = defaultdict(list)
        for connection in self._connections:
            first_sys_idx, second_sys_idx, first_idx, second_idx = connection.id()
            if first_sys_idx in location and second_sys_idx in location:
                if not hasattr(connection, "_connect_cls"):
                    connection.instantiate()  # raises the explanatory error
                key = (
                    connection._connect_cls,
                    id(location[first_sys_idx][0]),
                    id(location[second_sys_idx][0]),
                )
                groups[key].append(connection)
            else:
                self._add_connection_operators(
                    connection,
                    connection.instantiate(),
                    self[first_sys_idx],
                    first_idx,
                    self[second_sys_idx],
                    second_idx,
                )

        for (connect_cls, _, _), connections in groups.items():
            args = ()
            kwargs = defaultdict(list)
            first_block_idx, second_block_idx = [], []

            for connection in connections:
                first_sys_idx, second_sys_idx, first_idx, second_idx = connection.id()
                first_block, first_position = location[first_sys_idx]
                second_block, second_position = location[second_sys_idx]
                # The offset maps an index on a rod to an index on its block
                first_offset = first_block.start_idx_in_rod_nodes[first_position]
                second_offset = second_block.start_idx_in_rod_nodes[second_position]
                first_block_idx.append(
                    self._on_block(first_idx, first_offset, self[first_sys_idx])
                )
                second_block_idx.append(
                    self._on_block(second_idx, second_offset, self[second_sys_idx])
                )

                args += tuple(connection._args)
                for key, value in connection._kwargs.items():
                    kwargs[key].append(value)
                kwargs["first_sys_idx"].append(first_sys_idx)
                kwargs["second_sys_idx"].append(second_sys_idx)
                kwargs["first_sys_idx_offset"].append(first_offset)
                kwargs["second_sys_idx_offset"].append(second_offset)
                kwargs["first_sys_idx_on_block"].append(first_position)
                kwargs["second_sys_idx_on_block"].append(second_position)

            # The group runs in place of its first connection
            self._add_connection_operators(
                connections[0],
                connect_cls(*args, **kwargs),
                first_block,
                np.concatenate(first_block_idx),
                second_block,
                np.concatenate(second_block_idx),
            )

        self._connections = []
        del self._connections

    @staticmethod
    def _on_block(index, offset, system):
        """Convert indices on a system to indices on the block that stores it."""
        index = np.atleast_1d(np.asarray(index, dtype=np.int64))
        if np.any(index < 0):
            raise ValueError(
                "MemoryBlockConnections needs non-negative connection indices, "
                "because negative ones differ between nodes and elements. "
                "The system has {0} elements.".format(system.n_elems)
            )
        return index + offset

    def _add_connection_operators(
        self, connection, instance, system_one, index_one, system_two, index_two
    ):
        self._feature_group_synchronize.add_operators(
            connection,
            [
                functools.partial(
                    apply,
                    system_one=system_one,
                    index_one=index_one,
                    system_two=system_two,
                    index_two=index_two,
                )
                for apply in (instance.apply_forces, instance.apply_torques)
            ],
        )
