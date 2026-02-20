"""Differentiable AutoDock Vina scoring function implemented in PyTorch.

This module implements the five-term Vina scoring function as a
differentiable PyTorch module, enabling gradient-based optimization of
ligand poses and end-to-end learning through the scoring function.

The five scoring terms are:
    1. Gauss 1: Attractive Gaussian (width 0.5 Å, offset 0)
    2. Gauss 2: Attractive Gaussian (width 5.0 Å, offset 3.0 Å)
    3. Repulsion: Quadratic repulsion for close contacts
    4. Hydrophobic: Piecewise linear hydrophobic interaction
    5. Hydrogen bonding: Piecewise linear H-bond interaction

References
----------
.. [1] Trott, O., & Olson, A. J. (2010). AutoDock Vina: improving the
   speed and accuracy of docking with a new scoring function, efficient
   optimization, and multithreading. Journal of computational chemistry,
   31(2), 455-461.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from deepchem.models.docking.vina_atom_type import (
    VinaAtomType,
    build_hbond_acceptor_mask,
    build_hbond_donor_mask,
    build_hydrophobic_mask,
    build_vdw_radii_tensor,
)


class VinaScoreFunction(nn.Module):
    """Differentiable implementation of the AutoDock Vina scoring function.

    This module computes the Vina scoring function between two sets of
    atoms (typically protein and ligand). All operations are implemented
    in PyTorch to allow gradient computation with respect to atom
    coordinates.

    The total score is a weighted sum of five terms:

    .. math::

        s = w_1 \\cdot \\text{gauss}_1 + w_2 \\cdot \\text{gauss}_2
            + w_3 \\cdot \\text{repulsion} + w_4 \\cdot \\text{hydrophobic}
            + w_5 \\cdot \\text{hbond}

    Parameters
    ----------
    weights : Optional[torch.Tensor]
        Learnable or fixed weights for the 5 scoring terms. If None,
        the default Vina weights are used:
        ``[-0.0356, -0.00516, 0.840, -0.0351, -0.587]``.
    cutoff : float, default 8.0
        Distance cutoff in Angstroms. Atom pairs beyond this distance
        are ignored.
    learnable_weights : bool, default False
        If True, scoring weights are registered as ``nn.Parameter`` and
        can be optimized during training.

    Attributes
    ----------
    weights : torch.Tensor or nn.Parameter
        The 5 scoring term weights.
    cutoff : float
        Distance cutoff for pairwise interactions.

    Examples
    --------
    >>> import torch
    >>> from deepchem.models.docking.vina_score import VinaScoreFunction
    >>> scorer = VinaScoreFunction()
    >>> # 3 protein atoms, 2 ligand atoms
    >>> protein_coords = torch.randn(3, 3)
    >>> ligand_coords = torch.randn(2, 3, requires_grad=True)
    >>> protein_types = torch.tensor([0, 2, 8])  # C_H, N_P, O_A
    >>> ligand_types = torch.tensor([0, 7])      # C_H, O_D
    >>> score = scorer(protein_coords, ligand_coords,
    ...               protein_types, ligand_types)
    >>> score.backward()
    >>> ligand_coords.grad is not None
    True
    """

    # Default Vina weights from the original paper
    DEFAULT_WEIGHTS = torch.tensor(
        [-0.0356, -0.00516, 0.840, -0.0351, -0.587],
        dtype=torch.float32,
    )

    def __init__(
        self,
        weights: Optional[torch.Tensor] = None,
        cutoff: float = 8.0,
        learnable_weights: bool = False,
    ):
        super().__init__()

        if weights is None:
            weights = self.DEFAULT_WEIGHTS.clone()

        if learnable_weights:
            self.weights = nn.Parameter(weights)
        else:
            self.register_buffer('weights', weights)

        self.cutoff = cutoff

    def _compute_pairwise_distances(
        self,
        coords_a: torch.Tensor,
        coords_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute pairwise distances between two sets of coordinates.

        Parameters
        ----------
        coords_a : torch.Tensor
            Coordinates of shape ``(N, 3)``.
        coords_b : torch.Tensor
            Coordinates of shape ``(M, 3)``.

        Returns
        -------
        torch.Tensor
            Distance matrix of shape ``(N, M)``.
        """
        # (N, 1, 3) - (1, M, 3) -> (N, M, 3)
        diff = coords_a.unsqueeze(1) - coords_b.unsqueeze(0)
        # Add small epsilon for numerical stability in gradient
        dist = torch.sqrt(torch.sum(diff**2, dim=-1) + 1e-10)
        return dist

    def _compute_surface_distances(
        self,
        distances: torch.Tensor,
        radii_a: torch.Tensor,
        radii_b: torch.Tensor,
    ) -> torch.Tensor:
        """Compute surface distances (inter-atomic distance minus VDW radii).

        Parameters
        ----------
        distances : torch.Tensor
            Pairwise distance matrix of shape ``(N, M)``.
        radii_a : torch.Tensor
            VDW radii for set A, shape ``(N,)``.
        radii_b : torch.Tensor
            VDW radii for set B, shape ``(M,)``.

        Returns
        -------
        torch.Tensor
            Surface distance matrix of shape ``(N, M)``.
            Negative values indicate steric overlap.
        """
        # (N, 1) + (1, M) -> (N, M)
        sum_radii = radii_a.unsqueeze(1) + radii_b.unsqueeze(0)
        return distances - sum_radii

    def _gauss_term(
        self,
        surface_dist: torch.Tensor,
        offset: float,
        width: float,
    ) -> torch.Tensor:
        """Compute a Gaussian scoring term.

        .. math::

            \\text{gauss}(d) = \\exp\\left(-\\left(
            \\frac{d - o}{w}\\right)^2\\right)

        Parameters
        ----------
        surface_dist : torch.Tensor
            Surface distances of shape ``(N, M)``.
        offset : float
            Center of the Gaussian.
        width : float
            Width of the Gaussian.

        Returns
        -------
        torch.Tensor
            Gaussian term values of shape ``(N, M)``.
        """
        return torch.exp(-((surface_dist - offset) / width)**2)

    def _repulsion_term(
        self,
        surface_dist: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the repulsion scoring term.

        Quadratic penalty for negative surface distances (steric clashes):

        .. math::

            \\text{repulsion}(d) =
            \\begin{cases}
            d^2 & \\text{if } d < 0 \\\\
            0   & \\text{otherwise}
            \\end{cases}

        Parameters
        ----------
        surface_dist : torch.Tensor
            Surface distances of shape ``(N, M)``.

        Returns
        -------
        torch.Tensor
            Repulsion term values of shape ``(N, M)``.
        """
        return torch.where(
            surface_dist < 0,
            surface_dist**2,
            torch.zeros_like(surface_dist),
        )

    def _hydrophobic_term(
        self,
        surface_dist: torch.Tensor,
        hydro_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the hydrophobic interaction term.

        Piecewise linear function that is 1 when surface distance < 0.5 Å,
        0 when > 1.5 Å, and linearly interpolated in between. Only active
        for hydrophobic-hydrophobic atom pairs.

        Parameters
        ----------
        surface_dist : torch.Tensor
            Surface distances of shape ``(N, M)``.
        hydro_mask : torch.Tensor
            Boolean mask of shape ``(N, M)`` indicating hydrophobic
            atom pairs.

        Returns
        -------
        torch.Tensor
            Hydrophobic term values of shape ``(N, M)``.
        """
        # Piecewise linear: 1 at d<=0.5, 0 at d>=1.5, linear between
        value = 1.0 - (surface_dist - 0.5) / (1.5 - 0.5)
        value = torch.clamp(value, 0.0, 1.0)
        return value * hydro_mask.float()

    def _hbond_term(
        self,
        surface_dist: torch.Tensor,
        hbond_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the hydrogen bond interaction term.

        Piecewise linear function that is 1 when surface distance < -0.7 Å,
        0 when > 0 Å, and linearly interpolated in between. Only active
        for donor-acceptor atom pairs.

        Parameters
        ----------
        surface_dist : torch.Tensor
            Surface distances of shape ``(N, M)``.
        hbond_mask : torch.Tensor
            Boolean mask of shape ``(N, M)`` indicating donor-acceptor
            atom pairs.

        Returns
        -------
        torch.Tensor
            Hydrogen bond term values of shape ``(N, M)``.
        """
        # Piecewise linear: 1 at d<=-0.7, 0 at d>=0, linear between
        value = 1.0 - (surface_dist - (-0.7)) / (0.0 - (-0.7))
        value = torch.clamp(value, 0.0, 1.0)
        return value * hbond_mask.float()

    def compute_interaction_masks(
        self,
        types_a: torch.Tensor,
        types_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute hydrophobic and H-bond pairwise interaction masks.

        Parameters
        ----------
        types_a : torch.Tensor
            Atom types for set A, shape ``(N,)``.
        types_b : torch.Tensor
            Atom types for set B, shape ``(M,)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - hydro_mask: Boolean ``(N, M)`` mask for hydrophobic pairs
            - hbond_mask: Boolean ``(N, M)`` mask for H-bond donor-acceptor
              pairs
        """
        device = types_a.device

        hydro_a = build_hydrophobic_mask(types_a, device)
        hydro_b = build_hydrophobic_mask(types_b, device)
        # Both must be hydrophobic
        hydro_mask = hydro_a.unsqueeze(1) & hydro_b.unsqueeze(0)

        donor_a = build_hbond_donor_mask(types_a, device)
        donor_b = build_hbond_donor_mask(types_b, device)
        acceptor_a = build_hbond_acceptor_mask(types_a, device)
        acceptor_b = build_hbond_acceptor_mask(types_b, device)

        # Donor-acceptor in either direction
        hbond_mask = ((donor_a.unsqueeze(1) & acceptor_b.unsqueeze(0)) |
                      (acceptor_a.unsqueeze(1) & donor_b.unsqueeze(0)))

        return hydro_mask, hbond_mask

    def score_components(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_types: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute individual scoring term values.

        Parameters
        ----------
        protein_coords : torch.Tensor
            Protein atom coordinates of shape ``(N_p, 3)``.
        ligand_coords : torch.Tensor
            Ligand atom coordinates of shape ``(N_l, 3)``.
        protein_types : torch.Tensor
            Protein Vina atom types of shape ``(N_p,)``.
        ligand_types : torch.Tensor
            Ligand Vina atom types of shape ``(N_l,)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            - components: Tensor of shape ``(5,)`` with the summed value
              for each scoring term.
            - total_score: Scalar weighted sum of the 5 terms.
        """
        device = ligand_coords.device

        # Pairwise distances
        distances = self._compute_pairwise_distances(protein_coords,
                                                     ligand_coords)

        # Cutoff mask
        cutoff_mask = (distances < self.cutoff).float()

        # VDW radii
        radii_p = build_vdw_radii_tensor(protein_types, device)
        radii_l = build_vdw_radii_tensor(ligand_types, device)

        # Surface distances
        surface_dist = self._compute_surface_distances(distances, radii_p,
                                                       radii_l)

        # Interaction masks
        hydro_mask, hbond_mask = self.compute_interaction_masks(
            protein_types, ligand_types)

        # Compute the 5 terms
        gauss1 = self._gauss_term(surface_dist, offset=0.0, width=0.5)
        gauss2 = self._gauss_term(surface_dist, offset=3.0, width=2.0)
        repulsion = self._repulsion_term(surface_dist)
        hydrophobic = self._hydrophobic_term(surface_dist, hydro_mask)
        hbond = self._hbond_term(surface_dist, hbond_mask)

        # Apply cutoff and sum
        components = torch.stack([
            (gauss1 * cutoff_mask).sum(),
            (gauss2 * cutoff_mask).sum(),
            (repulsion * cutoff_mask).sum(),
            (hydrophobic * cutoff_mask).sum(),
            (hbond * cutoff_mask).sum(),
        ])

        total_score = (components * self.weights).sum()

        return components, total_score

    def forward(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_types: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the Vina score for a protein-ligand configuration.

        Parameters
        ----------
        protein_coords : torch.Tensor
            Protein atom coordinates of shape ``(N_p, 3)``.
        ligand_coords : torch.Tensor
            Ligand atom coordinates of shape ``(N_l, 3)``.
        protein_types : torch.Tensor
            Protein Vina atom types of shape ``(N_p,)``.
        ligand_types : torch.Tensor
            Ligand Vina atom types of shape ``(N_l,)``.

        Returns
        -------
        torch.Tensor
            Scalar Vina score. Lower (more negative) values indicate
            better binding.
        """
        _, total_score = self.score_components(protein_coords, ligand_coords,
                                               protein_types, ligand_types)
        return total_score


class VinaIntraScore(nn.Module):
    """Differentiable intra-molecular scoring for ligand internal energy.

    Computes the internal (intra-molecular) component of the Vina score
    for a single molecule. Only atom pairs separated by more than 3
    bonds are considered (1-4 and beyond interactions).

    Parameters
    ----------
    weights : Optional[torch.Tensor]
        Scoring weights for the 5 terms. Defaults to Vina defaults.
    cutoff : float, default 8.0
        Distance cutoff in Angstroms.

    Examples
    --------
    >>> import torch
    >>> from deepchem.models.docking.vina_score import VinaIntraScore
    >>> intra_scorer = VinaIntraScore()
    >>> coords = torch.randn(5, 3, requires_grad=True)
    >>> types = torch.tensor([0, 2, 8, 0, 7])
    >>> # Pairs separated by > 3 bonds
    >>> pair_mask = torch.zeros(5, 5, dtype=torch.bool)
    >>> pair_mask[0, 4] = True
    >>> pair_mask[4, 0] = True
    >>> score = intra_scorer(coords, types, pair_mask)
    """

    def __init__(
        self,
        weights: Optional[torch.Tensor] = None,
        cutoff: float = 8.0,
    ):
        super().__init__()
        self.scorer = VinaScoreFunction(weights=weights, cutoff=cutoff)

    def forward(
        self,
        coords: torch.Tensor,
        atom_types: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute intra-molecular Vina score.

        Parameters
        ----------
        coords : torch.Tensor
            Atom coordinates of shape ``(N, 3)``.
        atom_types : torch.Tensor
            Vina atom types of shape ``(N,)``.
        pair_mask : torch.Tensor
            Boolean mask of shape ``(N, N)`` indicating which atom
            pairs to include (typically pairs separated by >3 bonds).

        Returns
        -------
        torch.Tensor
            Scalar intra-molecular score.
        """
        device = coords.device
        n_atoms = coords.shape[0]

        # Pairwise distances (self interactions)
        distances = self.scorer._compute_pairwise_distances(coords, coords)

        # VDW radii
        radii = build_vdw_radii_tensor(atom_types, device)
        surface_dist = self.scorer._compute_surface_distances(
            distances, radii, radii)

        # Interaction masks
        hydro_mask, hbond_mask = self.scorer.compute_interaction_masks(
            atom_types, atom_types)

        # Cutoff and pair mask combined
        combined_mask = ((distances < self.scorer.cutoff) & pair_mask).float()

        # Compute terms
        gauss1 = self.scorer._gauss_term(surface_dist, 0.0, 0.5)
        gauss2 = self.scorer._gauss_term(surface_dist, 3.0, 2.0)
        repulsion = self.scorer._repulsion_term(surface_dist)
        hydrophobic = self.scorer._hydrophobic_term(surface_dist, hydro_mask)
        hbond = self.scorer._hbond_term(surface_dist, hbond_mask)

        components = torch.stack([
            (gauss1 * combined_mask).sum(),
            (gauss2 * combined_mask).sum(),
            (repulsion * combined_mask).sum(),
            (hydrophobic * combined_mask).sum(),
            (hbond * combined_mask).sum(),
        ])

        # Divide by 2 to avoid double-counting symmetric pairs
        return (components * self.scorer.weights).sum() / 2.0
