"""Differentiable pose parameterization and optimization for molecular docking.

This module provides the machinery for representing and optimizing ligand
poses in a differentiable manner. A pose is parameterized by:
    - Translation (3D vector)
    - Rotation (quaternion)
    - Torsion angles (one per rotatable bond)

All transformations are implemented as differentiable PyTorch operations,
enabling gradient-based pose optimization.

References
----------
.. [1] Trott, O., & Olson, A. J. (2010). AutoDock Vina.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert a unit quaternion to a 3x3 rotation matrix.

    Uses the Hamilton convention: q = (w, x, y, z).

    Parameters
    ----------
    q : torch.Tensor
        Quaternion of shape ``(4,)`` or ``(B, 4)``. Will be normalized
        internally.

    Returns
    -------
    torch.Tensor
        Rotation matrix of shape ``(3, 3)`` or ``(B, 3, 3)``.

    Examples
    --------
    >>> import torch
    >>> q = torch.tensor([1.0, 0.0, 0.0, 0.0])  # identity
    >>> R = quaternion_to_rotation_matrix(q)
    >>> torch.allclose(R, torch.eye(3), atol=1e-6)
    True
    """
    batched = q.dim() == 2
    if not batched:
        q = q.unsqueeze(0)

    # Normalize
    q = q / (torch.norm(q, dim=-1, keepdim=True) + 1e-10)

    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    # Rotation matrix elements
    R = torch.stack([
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ],
                    dim=-1).reshape(-1, 3, 3)

    if not batched:
        R = R.squeeze(0)

    return R


def apply_rotation(
    coords: torch.Tensor,
    quaternion: torch.Tensor,
    center: torch.Tensor,
) -> torch.Tensor:
    """Apply a rotation (specified by quaternion) around a center point.

    Parameters
    ----------
    coords : torch.Tensor
        Coordinates of shape ``(N, 3)``.
    quaternion : torch.Tensor
        Rotation quaternion of shape ``(4,)``.
    center : torch.Tensor
        Center of rotation of shape ``(3,)``.

    Returns
    -------
    torch.Tensor
        Rotated coordinates of shape ``(N, 3)``.
    """
    R = quaternion_to_rotation_matrix(quaternion)
    centered = coords - center.unsqueeze(0)
    rotated = torch.mm(centered, R.t())
    return rotated + center.unsqueeze(0)


def apply_torsion(
    coords: torch.Tensor,
    angle: torch.Tensor,
    axis_origin: torch.Tensor,
    axis_direction: torch.Tensor,
    atom_mask: torch.Tensor,
) -> torch.Tensor:
    """Apply a torsional rotation to a subset of atoms.

    Rotates atoms indicated by ``atom_mask`` around the axis defined
    by ``axis_origin`` and ``axis_direction`` by the given ``angle``.

    Parameters
    ----------
    coords : torch.Tensor
        Atom coordinates of shape ``(N, 3)``.
    angle : torch.Tensor
        Torsion angle in radians (scalar tensor).
    axis_origin : torch.Tensor
        Point on the rotation axis, shape ``(3,)``.
    axis_direction : torch.Tensor
        Unit direction vector of the rotation axis, shape ``(3,)``.
    atom_mask : torch.Tensor
        Boolean mask of shape ``(N,)`` selecting atoms to rotate.

    Returns
    -------
    torch.Tensor
        Updated coordinates of shape ``(N, 3)``.
    """
    # Rodrigues' rotation formula
    k = axis_direction / (torch.norm(axis_direction) + 1e-10)
    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)

    centered = coords - axis_origin.unsqueeze(0)

    # v_rot = v*cos(a) + (k x v)*sin(a) + k*(k.v)*(1-cos(a))
    k_cross_v = torch.cross(k.unsqueeze(0).expand_as(centered),
                            centered,
                            dim=-1)
    k_dot_v = (k.unsqueeze(0) * centered).sum(dim=-1, keepdim=True)

    rotated = (centered * cos_a + k_cross_v * sin_a + k.unsqueeze(0) * k_dot_v *
               (1 - cos_a))
    rotated = rotated + axis_origin.unsqueeze(0)

    # Only apply to masked atoms
    mask = atom_mask.unsqueeze(-1).float()
    return coords * (1 - mask) + rotated * mask


class LigandPose(nn.Module):
    """Differentiable parameterization of a ligand pose.

    A pose consists of a rigid-body transformation (translation +
    rotation) plus torsional degrees of freedom around rotatable bonds.

    Parameters
    ----------
    initial_coords : torch.Tensor
        Initial ligand coordinates of shape ``(N, 3)``.
    rotatable_bonds : List[Tuple[int, int, torch.Tensor]]
        List of rotatable bonds. Each entry is a tuple of:
        ``(atom_i, atom_j, downstream_mask)`` where ``atom_i`` and
        ``atom_j`` define the bond axis and ``downstream_mask`` is a
        boolean tensor of shape ``(N,)`` indicating which atoms
        rotate when this bond is rotated.
    center : Optional[torch.Tensor]
        Center of the ligand for rotation. If None, the centroid of
        ``initial_coords`` is used.

    Attributes
    ----------
    translation : nn.Parameter
        3D translation vector.
    quaternion : nn.Parameter
        Rotation quaternion (w, x, y, z).
    torsions : nn.Parameter
        Torsion angles in radians, one per rotatable bond.
    """

    def __init__(
        self,
        initial_coords: torch.Tensor,
        rotatable_bonds: Optional[List[Tuple[int, int, torch.Tensor]]] = None,
        center: Optional[torch.Tensor] = None,
    ):
        super().__init__()

        self.register_buffer('initial_coords', initial_coords.clone().detach())

        if center is None:
            center = initial_coords.mean(dim=0)
        self.register_buffer('center', center.clone().detach())

        # Rigid body parameters
        self.translation = nn.Parameter(torch.zeros(3))
        self.quaternion = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0]))

        # Torsional parameters
        if rotatable_bonds is None:
            rotatable_bonds = []

        self.n_torsions = len(rotatable_bonds)
        if self.n_torsions > 0:
            self.torsions = nn.Parameter(torch.zeros(self.n_torsions))
        else:
            self.register_buffer('torsions', torch.zeros(0))

        # Store bond info as buffers
        self._bond_atom_i = []
        self._bond_atom_j = []
        self._bond_masks = []
        for i, (atom_i, atom_j, mask) in enumerate(rotatable_bonds):
            self._bond_atom_i.append(atom_i)
            self._bond_atom_j.append(atom_j)
            self.register_buffer(f'bond_mask_{i}', mask.clone().detach())
            self._bond_masks.append(mask)

    def forward(self) -> torch.Tensor:
        """Compute the current ligand coordinates from the pose parameters.

        Returns
        -------
        torch.Tensor
            Transformed coordinates of shape ``(N, 3)``.
        """
        coords = self.initial_coords.clone()

        # 1. Apply torsional rotations
        for i in range(self.n_torsions):
            atom_i = self._bond_atom_i[i]
            atom_j = self._bond_atom_j[i]
            mask = getattr(self, f'bond_mask_{i}')

            axis_origin = coords[atom_i]
            axis_dir = coords[atom_j] - coords[atom_i]

            coords = apply_torsion(coords, self.torsions[i], axis_origin,
                                   axis_dir, mask)

        # 2. Apply rigid body rotation
        coords = apply_rotation(coords, self.quaternion, self.center)

        # 3. Apply translation
        coords = coords + self.translation.unsqueeze(0)

        return coords

    def num_degrees_of_freedom(self) -> int:
        """Return the total number of degrees of freedom.

        Returns
        -------
        int
            6 (rigid body) + number of torsions.
        """
        return 6 + self.n_torsions


class PoseOptimizer:
    """Gradient-based optimizer for ligand pose during docking.

    This replaces the Monte Carlo search in original Vina with a
    differentiable gradient-based optimization using LBFGS or Adam.

    Parameters
    ----------
    scoring_function : nn.Module
        The Vina scoring function module.
    learning_rate : float, default 0.01
        Learning rate for the optimizer.
    max_iterations : int, default 100
        Maximum number of optimization steps.
    optimizer_type : str, default 'lbfgs'
        Optimizer type. One of ``'lbfgs'``, ``'adam'``, ``'sgd'``.
    convergence_tol : float, default 1e-6
        Convergence tolerance on the score change.

    Examples
    --------
    >>> import torch
    >>> from deepchem.models.docking.vina_score import VinaScoreFunction
    >>> from deepchem.models.docking.pose_generation import (
    ...     LigandPose, PoseOptimizer
    ... )
    >>> scorer = VinaScoreFunction()
    >>> ligand_coords = torch.randn(5, 3)
    >>> pose = LigandPose(ligand_coords)
    >>> optimizer = PoseOptimizer(scorer, max_iterations=10)
    """

    def __init__(
        self,
        scoring_function: nn.Module,
        learning_rate: float = 0.01,
        max_iterations: int = 100,
        optimizer_type: str = 'lbfgs',
        convergence_tol: float = 1e-6,
    ):
        self.scoring_function = scoring_function
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.optimizer_type = optimizer_type.lower()
        self.convergence_tol = convergence_tol

    def optimize(
        self,
        pose: LigandPose,
        protein_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_types: torch.Tensor,
        intra_scorer: Optional[nn.Module] = None,
        intra_pair_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Optimize a ligand pose to minimize the Vina score.

        Parameters
        ----------
        pose : LigandPose
            The ligand pose to optimize. Its parameters will be modified
            in-place.
        protein_coords : torch.Tensor
            Protein coordinates of shape ``(N_p, 3)``.
        protein_types : torch.Tensor
            Protein Vina atom types of shape ``(N_p,)``.
        ligand_types : torch.Tensor
            Ligand Vina atom types of shape ``(N_l,)``.
        intra_scorer : nn.Module, optional
            Intra-molecular scoring module.
        intra_pair_mask : torch.Tensor, optional
            Pair mask for intra-molecular scoring.

        Returns
        -------
        Tuple[torch.Tensor, float]
            - Final ligand coordinates of shape ``(N_l, 3)``.
            - Final score as a float.
        """
        params = list(pose.parameters())

        if self.optimizer_type == 'lbfgs':
            optimizer = torch.optim.LBFGS(
                params,
                lr=self.learning_rate,
                max_iter=20,
                line_search_fn='strong_wolfe',
            )
        elif self.optimizer_type == 'adam':
            optimizer = torch.optim.Adam(params, lr=self.learning_rate)
        elif self.optimizer_type == 'sgd':
            optimizer = torch.optim.SGD(params,
                                        lr=self.learning_rate,
                                        momentum=0.9)
        else:
            raise ValueError(f"Unknown optimizer type: {self.optimizer_type}")

        prev_score = float('inf')
        best_score = float('inf')
        best_coords = None

        for step in range(self.max_iterations):
            if self.optimizer_type == 'lbfgs':

                def closure():
                    optimizer.zero_grad()
                    ligand_coords = pose()
                    score = self.scoring_function(
                        protein_coords,
                        ligand_coords,
                        protein_types,
                        ligand_types,
                    )
                    if (intra_scorer is not None and
                            intra_pair_mask is not None):
                        score = score + intra_scorer(
                            ligand_coords, ligand_types, intra_pair_mask)
                    score.backward()
                    return score

                optimizer.step(closure)

                # Evaluate final score
                with torch.no_grad():
                    ligand_coords = pose()
                    score = self.scoring_function(
                        protein_coords,
                        ligand_coords,
                        protein_types,
                        ligand_types,
                    )
                    if (intra_scorer is not None and
                            intra_pair_mask is not None):
                        score = score + intra_scorer(
                            ligand_coords, ligand_types, intra_pair_mask)
                    current_score = score.item()
            else:
                optimizer.zero_grad()
                ligand_coords = pose()
                score = self.scoring_function(
                    protein_coords,
                    ligand_coords,
                    protein_types,
                    ligand_types,
                )
                if (intra_scorer is not None and intra_pair_mask is not None):
                    score = score + intra_scorer(ligand_coords, ligand_types,
                                                 intra_pair_mask)
                score.backward()
                optimizer.step()
                current_score = score.item()

            if current_score < best_score:
                best_score = current_score
                best_coords = pose().detach().clone()

            if abs(prev_score - current_score) < self.convergence_tol:
                break

            prev_score = current_score

        if best_coords is None:
            best_coords = pose().detach()

        return best_coords, best_score
