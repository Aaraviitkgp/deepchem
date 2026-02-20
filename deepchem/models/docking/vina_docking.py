"""Differentiable molecular docking using the Vina scoring function.

This module provides a high-level interface for performing differentiable
molecular docking, combining the Vina scoring function with gradient-based
pose optimization.

The implementation follows the AutoDock Vina algorithm but replaces the
stochastic Monte Carlo search with differentiable gradient-based
optimization, enabling:

    - End-to-end differentiable docking pipelines
    - Integration with neural network models for learned scoring
    - Gradient-based sensitivity analysis

References
----------
.. [1] Trott, O., & Olson, A. J. (2010). AutoDock Vina: improving the
   speed and accuracy of docking with a new scoring function, efficient
   optimization, and multithreading. Journal of computational chemistry,
   31(2), 455-461.

Examples
--------
>>> import torch
>>> from deepchem.models.docking.vina_docking import DifferentiableVinaDocking
>>> docker = DifferentiableVinaDocking()
>>> protein_coords = torch.randn(50, 3)
>>> protein_types = torch.randint(0, 17, (50,))
>>> ligand_coords = torch.randn(10, 3)
>>> ligand_types = torch.randint(0, 17, (10,))
>>> result = docker.dock(
...     protein_coords, protein_types,
...     ligand_coords, ligand_types,
... )
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from deepchem.models.docking.pose_generation import (
    LigandPose,
    PoseOptimizer,
)
from deepchem.models.docking.vina_score import (
    VinaIntraScore,
    VinaScoreFunction,
)


@dataclass
class DockingResult:
    """Container for docking results.

    Attributes
    ----------
    ligand_coords : torch.Tensor
        Optimized ligand coordinates of shape ``(N_l, 3)``.
    score : float
        Final Vina score (kcal/mol).
    inter_score : float
        Intermolecular interaction score.
    intra_score : float
        Intramolecular (ligand internal) score.
    score_components : Optional[torch.Tensor]
        Individual scoring term values, shape ``(5,)``.
    pose : Optional[LigandPose]
        The optimized pose object (retains gradient information).
    """
    ligand_coords: torch.Tensor
    score: float
    inter_score: float
    intra_score: float
    score_components: Optional[torch.Tensor] = None
    pose: Optional[LigandPose] = None


class DifferentiableVinaDocking(nn.Module):
    """Differentiable molecular docking using the Vina scoring function.

    This module performs molecular docking by optimizing ligand pose
    parameters (translation, rotation, torsions) to minimize the Vina
    scoring function. The entire pipeline is differentiable with respect
    to both the pose parameters and (optionally) the scoring function
    weights.

    Parameters
    ----------
    scoring_weights : Optional[torch.Tensor]
        Custom weights for the 5 Vina scoring terms. If None, default
        Vina weights are used.
    cutoff : float, default 8.0
        Distance cutoff for pairwise interactions in Angstroms.
    num_poses : int, default 9
        Number of initial poses to generate and optimize.
    max_optimization_steps : int, default 100
        Maximum number of gradient-based optimization steps per pose.
    learning_rate : float, default 0.01
        Learning rate for pose optimization.
    optimizer_type : str, default 'adam'
        Optimizer for pose refinement. One of ``'lbfgs'``, ``'adam'``,
        ``'sgd'``.
    box_center : Optional[torch.Tensor]
        Center of the search box, shape ``(3,)``. If None, the centroid
        of the protein is used.
    box_size : Optional[torch.Tensor]
        Size of the search box in each dimension, shape ``(3,)``. If
        None, defaults to ``[20, 20, 20]`` Angstroms.
    learnable_weights : bool, default False
        If True, scoring weights become learnable parameters.
    seed : Optional[int]
        Random seed for reproducibility of initial pose generation.

    Examples
    --------
    >>> import torch
    >>> from deepchem.models.docking.vina_docking import (
    ...     DifferentiableVinaDocking
    ... )
    >>> docker = DifferentiableVinaDocking(num_poses=3, max_optimization_steps=10)
    >>> protein_coords = torch.randn(20, 3) * 5
    >>> protein_types = torch.randint(0, 12, (20,))
    >>> ligand_coords = torch.randn(8, 3)
    >>> ligand_types = torch.randint(0, 12, (8,))
    >>> result = docker.dock(
    ...     protein_coords, protein_types,
    ...     ligand_coords, ligand_types,
    ... )
    >>> result.score < float('inf')
    True
    """

    def __init__(
        self,
        scoring_weights: Optional[torch.Tensor] = None,
        cutoff: float = 8.0,
        num_poses: int = 9,
        max_optimization_steps: int = 100,
        learning_rate: float = 0.01,
        optimizer_type: str = 'adam',
        box_center: Optional[torch.Tensor] = None,
        box_size: Optional[torch.Tensor] = None,
        learnable_weights: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()

        self.scorer = VinaScoreFunction(
            weights=scoring_weights,
            cutoff=cutoff,
            learnable_weights=learnable_weights,
        )
        self.intra_scorer = VinaIntraScore(
            weights=scoring_weights,
            cutoff=cutoff,
        )
        self.num_poses = num_poses
        self.max_optimization_steps = max_optimization_steps
        self.learning_rate = learning_rate
        self.optimizer_type = optimizer_type
        self.seed = seed

        if box_center is not None:
            self.register_buffer('box_center', box_center)
        else:
            self.box_center = None

        if box_size is not None:
            self.register_buffer('box_size', box_size)
        else:
            self.register_buffer(
                'box_size',
                torch.tensor([20.0, 20.0, 20.0]),
            )

    def _generate_initial_poses(
        self,
        ligand_coords: torch.Tensor,
        box_center: torch.Tensor,
        rotatable_bonds: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
    ) -> List[LigandPose]:
        """Generate diverse initial poses within the search box.

        Parameters
        ----------
        ligand_coords : torch.Tensor
            Initial ligand coordinates of shape ``(N_l, 3)``.
        box_center : torch.Tensor
            Center of the search box, shape ``(3,)``.
        rotatable_bonds : list, optional
            Rotatable bond definitions.

        Returns
        -------
        List[LigandPose]
            List of initial poses.
        """
        if self.seed is not None:
            torch.manual_seed(self.seed)

        poses = []
        device = ligand_coords.device
        half_box = self.box_size.to(device) / 2.0

        for i in range(self.num_poses):
            pose = LigandPose(
                initial_coords=ligand_coords,
                rotatable_bonds=rotatable_bonds,
                center=ligand_coords.mean(dim=0),
            ).to(device)

            # Random translation within box
            with torch.no_grad():
                random_translation = ((torch.rand(3, device=device) - 0.5) *
                                      2.0 * half_box)
                # Shift to box center
                ligand_center = ligand_coords.mean(dim=0)
                pose.translation.copy_(box_center - ligand_center +
                                       random_translation)

                # Random rotation (random quaternion)
                u = torch.rand(3, device=device)
                q = torch.tensor([
                    torch.sqrt(1 - u[0]) * torch.sin(2 * math.pi * u[1]),
                    torch.sqrt(1 - u[0]) * torch.cos(2 * math.pi * u[1]),
                    torch.sqrt(u[0]) * torch.sin(2 * math.pi * u[2]),
                    torch.sqrt(u[0]) * torch.cos(2 * math.pi * u[2]),
                ],
                                 device=device)
                pose.quaternion.copy_(q)

                # Random torsion angles
                if pose.n_torsions > 0:
                    random_torsions = (
                        torch.rand(pose.n_torsions, device=device) * 2 * math.pi
                        - math.pi)
                    pose.torsions.copy_(random_torsions)

            poses.append(pose)

        return poses

    def dock(
        self,
        protein_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_coords: torch.Tensor,
        ligand_types: torch.Tensor,
        rotatable_bonds: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
        intra_pair_mask: Optional[torch.Tensor] = None,
        box_center: Optional[torch.Tensor] = None,
    ) -> DockingResult:
        """Perform differentiable docking.

        Generates multiple initial poses and optimizes each using
        gradient descent on the Vina score, returning the best result.

        Parameters
        ----------
        protein_coords : torch.Tensor
            Protein atom coordinates of shape ``(N_p, 3)``.
        protein_types : torch.Tensor
            Protein Vina atom types of shape ``(N_p,)``.
        ligand_coords : torch.Tensor
            Initial ligand atom coordinates of shape ``(N_l, 3)``.
        ligand_types : torch.Tensor
            Ligand Vina atom types of shape ``(N_l,)``.
        rotatable_bonds : list, optional
            List of ``(atom_i, atom_j, downstream_mask)`` tuples
            defining rotatable bonds.
        intra_pair_mask : torch.Tensor, optional
            Boolean mask of shape ``(N_l, N_l)`` for intra-molecular
            scoring. If None, intra-molecular scoring is skipped.
        box_center : torch.Tensor, optional
            Override search box center. If None, uses the constructor
            value or protein centroid.

        Returns
        -------
        DockingResult
            The best docking result among all optimized poses.
        """
        device = ligand_coords.device

        if box_center is None:
            if self.box_center is not None:
                box_center = self.box_center.to(device)
            else:
                box_center = protein_coords.mean(dim=0)

        # Generate initial poses
        poses = self._generate_initial_poses(ligand_coords, box_center,
                                             rotatable_bonds)

        # Create pose optimizer
        pose_optimizer = PoseOptimizer(
            scoring_function=self.scorer,
            learning_rate=self.learning_rate,
            max_iterations=self.max_optimization_steps,
            optimizer_type=self.optimizer_type,
        )

        # Optimize each pose
        best_result = None
        best_total_score = float('inf')

        for pose in poses:
            # Optimize
            final_coords, inter_score = pose_optimizer.optimize(
                pose=pose,
                protein_coords=protein_coords,
                protein_types=protein_types,
                ligand_types=ligand_types,
                intra_scorer=(self.intra_scorer
                              if intra_pair_mask is not None else None),
                intra_pair_mask=intra_pair_mask,
            )

            # Compute final scores
            with torch.no_grad():
                components, inter = self.scorer.score_components(
                    protein_coords,
                    final_coords,
                    protein_types,
                    ligand_types,
                )
                intra = 0.0
                if intra_pair_mask is not None:
                    intra = self.intra_scorer(final_coords, ligand_types,
                                              intra_pair_mask).item()

                total = inter.item() + intra

            if total < best_total_score:
                best_total_score = total
                best_result = DockingResult(
                    ligand_coords=final_coords,
                    score=total,
                    inter_score=inter.item(),
                    intra_score=intra,
                    score_components=components.detach(),
                    pose=pose,
                )

        return best_result

    def score(
        self,
        protein_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_coords: torch.Tensor,
        ligand_types: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the Vina score for a given protein-ligand configuration.

        This is a convenience method that simply evaluates the scoring
        function without performing any optimization.

        Parameters
        ----------
        protein_coords : torch.Tensor
            Protein atom coordinates of shape ``(N_p, 3)``.
        protein_types : torch.Tensor
            Protein Vina atom types of shape ``(N_p,)``.
        ligand_coords : torch.Tensor
            Ligand atom coordinates of shape ``(N_l, 3)``.
        ligand_types : torch.Tensor
            Ligand Vina atom types of shape ``(N_l,)``.

        Returns
        -------
        torch.Tensor
            Scalar Vina score.
        """
        return self.scorer(
            protein_coords,
            ligand_coords,
            protein_types,
            ligand_types,
        )

    def forward(
        self,
        protein_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_coords: torch.Tensor,
        ligand_types: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass computes the Vina score.

        This enables the module to be used in differentiable pipelines
        where the score needs to be backpropagated through.

        Parameters
        ----------
        protein_coords : torch.Tensor
            Protein atom coordinates of shape ``(N_p, 3)``.
        protein_types : torch.Tensor
            Protein Vina atom types of shape ``(N_p,)``.
        ligand_coords : torch.Tensor
            Ligand atom coordinates of shape ``(N_l, 3)``.
        ligand_types : torch.Tensor
            Ligand Vina atom types of shape ``(N_l,)``.

        Returns
        -------
        torch.Tensor
            Scalar Vina score.
        """
        return self.score(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
        )
