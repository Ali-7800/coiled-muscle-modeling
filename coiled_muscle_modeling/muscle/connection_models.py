from coiled_muscle_modeling.muscle.interaction_classes import (
    FixedElementParallelConnection,
)
from coiled_muscle_modeling.muscle.interaction_blocks import (
    InteractionBlockCollection
)
from coiled_muscle_modeling.muscle.property_base import (HierarchicalMuscleBase,)

class MultiFixedElementParallelConnectionModel(HierarchicalMuscleBase.NoInteractionModel):
    def __init__(
        self,
        central_connection_blocks:InteractionBlockCollection,
        neighbor_connection_blocks:InteractionBlockCollection,
        n_neighbors:int,
        ) -> None:
        super().__init__()
        self.central_connection_blocks = central_connection_blocks
        self.neighbor_connection_blocks = neighbor_connection_blocks
        self.n_neighbors = n_neighbors
        
    def connect_rods(self,simulation,rod_id_pairs,muscle_rods,n_elem):
        """
        Apply a multi connection model between muscle fibers in muscle in simulation.
        central connection is based on self.central_connection
        neighboring connections are based on self.neighbor_connection

        Parameters
        ----------
        simulation :
            Elastica Simulation
        Returns
        -------

        """
        central_connection_blocks = self.central_connection_blocks
        class CenterConnection(FixedElementParallelConnection):
            def __init__(self,rod_one,rod_two,**kwargs) -> None:
                FixedElementParallelConnection.__init__(
                        self,
                        distance_block=central_connection_blocks.distance_block(rod_one=rod_one,rod_two=rod_two),
                        adhesion_block=central_connection_blocks.adhesion_block,
                        contact_block=central_connection_blocks.contact_block,
                        friction_block =central_connection_blocks.friction_block,
                        torque_block =central_connection_blocks.torque_block,
                )
        
        neighbor_connection_blocks = self.neighbor_connection_blocks
        class NeighborConnection(FixedElementParallelConnection):
            def __init__(self,rod_one,rod_two,**kwargs) -> None:
                FixedElementParallelConnection.__init__(
                    self,
                    distance_block= neighbor_connection_blocks.distance_block(rod_one=rod_one,rod_two=rod_two),
                    adhesion_block= neighbor_connection_blocks.adhesion_block,
                    contact_block= neighbor_connection_blocks.contact_block,
                    friction_block = neighbor_connection_blocks.friction_block,
                    torque_block = neighbor_connection_blocks.torque_block,
                )

        for pair in rod_id_pairs:
            simulation.connect(
                first_rod=muscle_rods[pair[0]],
                second_rod=muscle_rods[pair[1]],
                first_connect_idx=list(range(n_elem)),
                second_connect_idx=list(range(n_elem)),
            ).using(
                CenterConnection,
                rod_one = muscle_rods[pair[0]],
                rod_two = muscle_rods[pair[1]],
            )
            for i in range(self.n_neighbors):
                simulation.connect(
                    first_rod=muscle_rods[pair[0]],
                    second_rod=muscle_rods[pair[1]],
                    first_connect_idx=list(range(i+1,n_elem)),
                    second_connect_idx=list(range(n_elem-i-1)),
                ).using(
                NeighborConnection,
                rod_one = muscle_rods[pair[0]],
                rod_two = muscle_rods[pair[1]],
                )
                simulation.connect(
                    first_rod=muscle_rods[pair[0]],
                    second_rod=muscle_rods[pair[1]],
                    first_connect_idx=list(range(n_elem-i-1)),
                    second_connect_idx=list(range(i+1,n_elem)),
                ).using(
                NeighborConnection,
                rod_one = muscle_rods[pair[0]],
                rod_two = muscle_rods[pair[1]],
             )
