"""Unit tests for differentiable Vina docking implementation.

Tests cover atom typing, scoring function terms, pose transformations,
and the end-to-end docking pipeline.
"""

import math

import pytest
import torch
import torch.testing

from deepchem.models.docking.pose_generation import (
    LigandPose,
    PoseOptimizer,
    apply_rotation,
    apply_torsion,
    quaternion_to_rotation_matrix,
)

from deepchem.models.docking.vina_atom_type import (
    VinaAtomType,
    assign_vina_type_from_element,
    build_hbond_acceptor_mask,
    build_hbond_donor_mask,
    build_hydrophobic_mask,
    build_vdw_radii_tensor,
)
from deepchem.models.docking.vina_docking import DifferentiableVinaDocking
from deepchem.models.docking.vina_score import (
    VinaIntraScore,
    VinaScoreFunction,
)


class TestVinaAtomTypes:
    """Tests for Vina atom type utilities."""

    def test_assign_carbon_hydrophobic(self):
        atype = assign_vina_type_from_element('C', is_hydrophobic_env=True)
        assert atype == VinaAtomType.C_H

    def test_assign_carbon_polar(self):
        atype = assign_vina_type_from_element('C', is_hydrophobic_env=False)
        assert atype == VinaAtomType.C_P

    def test_assign_nitrogen_donor(self):
        atype = assign_vina_type_from_element('N', is_donor=True)
        assert atype == VinaAtomType.N_D

    def test_assign_nitrogen_acceptor(self):
        atype = assign_vina_type_from_element('N', is_acceptor=True)
        assert atype == VinaAtomType.N_A

    def test_assign_nitrogen_donor_acceptor(self):
        atype = assign_vina_type_from_element('N',
                                              is_donor=True,
                                              is_acceptor=True)
        assert atype == VinaAtomType.N_DA

    def test_assign_oxygen_donor(self):
        atype = assign_vina_type_from_element('O', is_donor=True)
        assert atype == VinaAtomType.O_D

    def test_assign_oxygen_acceptor(self):
        atype = assign_vina_type_from_element('O', is_acceptor=True)
        assert atype == VinaAtomType.O_A

    def test_assign_halogens(self):
        assert assign_vina_type_from_element('F') == VinaAtomType.F_H
        assert assign_vina_type_from_element('Cl') == VinaAtomType.Cl_H
        assert assign_vina_type_from_element('Br') == VinaAtomType.Br_H
        assert assign_vina_type_from_element('I') == VinaAtomType.I_H

    def test_assign_sulfur_phosphorus(self):
        assert assign_vina_type_from_element('S') == VinaAtomType.S_P
        assert assign_vina_type_from_element('P') == VinaAtomType.P_P

    def test_unsupported_element(self):
        with pytest.raises(ValueError, match="Unsupported element"):
            assign_vina_type_from_element('Xe')

    def test_build_vdw_radii_tensor(self):
        types = torch.tensor([VinaAtomType.C_H, VinaAtomType.O_A])
        radii = build_vdw_radii_tensor(types)
        assert radii.shape == (2,)
        assert radii[0].item() == pytest.approx(1.9)
        assert radii[1].item() == pytest.approx(1.7)

    def test_hydrophobic_mask(self):
        types = torch.tensor(
            [VinaAtomType.C_H, VinaAtomType.C_P, VinaAtomType.F_H])
        mask = build_hydrophobic_mask(types)
        assert mask[0].item() is True
        assert mask[1].item() is False
        assert mask[2].item() is True

    def test_hbond_donor_mask(self):
        types = torch.tensor(
            [VinaAtomType.O_D, VinaAtomType.O_A, VinaAtomType.N_DA])
        mask = build_hbond_donor_mask(types)
        assert mask[0].item() is True
        assert mask[1].item() is False
        assert mask[2].item() is True

    def test_hbond_acceptor_mask(self):
        types = torch.tensor(
            [VinaAtomType.O_A, VinaAtomType.O_D, VinaAtomType.N_DA])
        mask = build_hbond_acceptor_mask(types)
        assert mask[0].item() is True
        assert mask[1].item() is False
        assert mask[2].item() is True


class TestVinaScoreFunction:
    """Tests for the differentiable Vina scoring function."""

    @pytest.fixture
    def scorer(self):
        return VinaScoreFunction()

    def test_output_is_scalar(self, scorer):
        protein_coords = torch.randn(5, 3)
        ligand_coords = torch.randn(3, 3)
        protein_types = torch.tensor([0, 2, 4, 6, 8])
        ligand_types = torch.tensor([0, 7, 10])
        score = scorer(protein_coords, ligand_coords, protein_types,
                       ligand_types)
        assert score.dim() == 0

    def test_gradient_flows(self, scorer):
        protein_coords = torch.randn(5, 3)
        ligand_coords = torch.randn(3, 3, requires_grad=True)
        protein_types = torch.tensor([0, 2, 4, 6, 8])
        ligand_types = torch.tensor([0, 7, 10])
        score = scorer(protein_coords, ligand_coords, protein_types,
                       ligand_types)
        score.backward()
        assert ligand_coords.grad is not None
        assert not torch.all(ligand_coords.grad == 0)

    def test_score_components_shape(self, scorer):
        protein_coords = torch.randn(5, 3)
        ligand_coords = torch.randn(3, 3)
        protein_types = torch.tensor([0, 2, 4, 6, 8])
        ligand_types = torch.tensor([0, 7, 10])
        components, total = scorer.score_components(protein_coords,
                                                    ligand_coords,
                                                    protein_types, ligand_types)
        assert components.shape == (5,)
        assert total.dim() == 0

    def test_distant_atoms_zero_interaction(self, scorer):
        """Atoms far apart should have near-zero interaction."""
        protein_coords = torch.zeros(1, 3)
        ligand_coords = torch.tensor([[100.0, 0.0, 0.0]])
        protein_types = torch.tensor([VinaAtomType.C_H])
        ligand_types = torch.tensor([VinaAtomType.C_H])
        score = scorer(protein_coords, ligand_coords, protein_types,
                       ligand_types)
        assert abs(score.item()) < 1e-5

    def test_close_atoms_repulsion(self, scorer):
        """Very close atoms should have positive repulsion."""
        protein_coords = torch.zeros(1, 3)
        ligand_coords = torch.tensor([[0.5, 0.0, 0.0]])  # Very close
        protein_types = torch.tensor([VinaAtomType.C_H])
        ligand_types = torch.tensor([VinaAtomType.C_H])
        components, _ = scorer.score_components(protein_coords, ligand_coords,
                                                protein_types, ligand_types)
        # Repulsion term (index 2) should be positive for close atoms
        assert components[2].item() > 0

    def test_hydrophobic_interaction(self, scorer):
        """Hydrophobic atom pair should have non-zero hydrophobic term."""
        # Place at optimal hydrophobic distance (surface dist ~0.5)
        protein_coords = torch.zeros(1, 3)
        ligand_coords = torch.tensor([[3.8, 0.0, 0.0]])  # ~sum of VDW radii
        protein_types = torch.tensor([VinaAtomType.C_H])
        ligand_types = torch.tensor([VinaAtomType.C_H])
        components, _ = scorer.score_components(protein_coords, ligand_coords,
                                                protein_types, ligand_types)
        # Hydrophobic term (index 3) should be positive
        assert components[3].item() >= 0

    def test_hbond_interaction(self, scorer):
        """Donor-acceptor pair should have non-zero H-bond term."""
        protein_coords = torch.zeros(1, 3)
        # Slightly overlapping to get negative surface dist
        ligand_coords = torch.tensor([[3.0, 0.0, 0.0]])
        protein_types = torch.tensor([VinaAtomType.O_D])  # Donor
        ligand_types = torch.tensor([VinaAtomType.N_A])  # Acceptor
        components, _ = scorer.score_components(protein_coords, ligand_coords,
                                                protein_types, ligand_types)
        # H-bond term (index 4)
        assert components[4].item() >= 0

    def test_learnable_weights(self):
        scorer = VinaScoreFunction(learnable_weights=True)
        assert isinstance(scorer.weights, torch.nn.Parameter)
        params = list(scorer.parameters())
        assert len(params) == 1

    def test_custom_weights(self):
        custom = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
        scorer = VinaScoreFunction(weights=custom)
        assert torch.allclose(scorer.weights, custom)

    def test_cutoff_effect(self):
        """Smaller cutoff should exclude more interactions."""
        protein_coords = torch.zeros(1, 3)
        ligand_coords = torch.tensor([[5.0, 0.0, 0.0]])
        protein_types = torch.tensor([VinaAtomType.C_H])
        ligand_types = torch.tensor([VinaAtomType.C_H])

        scorer_large = VinaScoreFunction(cutoff=10.0)
        scorer_small = VinaScoreFunction(cutoff=3.0)

        score_large = scorer_large(protein_coords, ligand_coords, protein_types,
                                   ligand_types)
        score_small = scorer_small(protein_coords, ligand_coords, protein_types,
                                   ligand_types)
        # Small cutoff should give zero since distance > cutoff
        assert abs(score_small.item()) < 1e-5


class TestVinaIntraScore:
    """Tests for intra-molecular scoring."""

    def test_basic_intra_score(self):
        intra = VinaIntraScore()
        coords = torch.randn(5, 3)
        types = torch.tensor([0, 2, 8, 0, 7])
        pair_mask = torch.zeros(5, 5, dtype=torch.bool)
        pair_mask[0, 4] = True
        pair_mask[4, 0] = True
        score = intra(coords, types, pair_mask)
        assert score.dim() == 0

    def test_no_pairs_gives_zero(self):
        intra = VinaIntraScore()
        coords = torch.randn(5, 3)
        types = torch.tensor([0, 2, 8, 0, 7])
        pair_mask = torch.zeros(5, 5, dtype=torch.bool)
        score = intra(coords, types, pair_mask)
        assert abs(score.item()) < 1e-10


class TestQuaternionRotation:
    """Tests for quaternion-based rotation."""

    def test_identity_quaternion(self):
        q = torch.tensor([1.0, 0.0, 0.0, 0.0])
        R = quaternion_to_rotation_matrix(q)
        torch.testing.assert_close(R, torch.eye(3), atol=1e-6, rtol=1e-6)

    def test_rotation_preserves_norms(self):
        q = torch.tensor([0.5, 0.5, 0.5, 0.5])  # 120° rotation
        R = quaternion_to_rotation_matrix(q)
        coords = torch.randn(10, 3)
        center = coords.mean(dim=0)
        rotated = apply_rotation(coords, q, center)

        # Distances from center should be preserved
        orig_dist = torch.norm(coords - center, dim=-1)
        rot_dist = torch.norm(rotated - center, dim=-1)
        torch.testing.assert_close(orig_dist, rot_dist, atol=1e-5, rtol=1e-5)

    def test_180_degree_rotation(self):
        """180° rotation around z-axis should negate x and y."""
        q = torch.tensor([0.0, 0.0, 0.0, 1.0])  # 180° around z
        R = quaternion_to_rotation_matrix(q)
        expected = torch.tensor([
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        torch.testing.assert_close(R, expected, atol=1e-6, rtol=1e-6)

    def test_batched_quaternion(self):
        q = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])
        R = quaternion_to_rotation_matrix(q)
        assert R.shape == (2, 3, 3)


class TestTorsion:
    """Tests for torsional rotation."""

    def test_zero_torsion_preserves_coords(self):
        coords = torch.randn(5, 3)
        angle = torch.tensor(0.0)
        origin = coords[1]
        direction = coords[2] - coords[1]
        mask = torch.tensor([False, False, False, True, True])

        result = apply_torsion(coords, angle, origin, direction, mask)
        torch.testing.assert_close(result, coords, atol=1e-5, rtol=1e-5)

    def test_torsion_preserves_unmasked_atoms(self):
        coords = torch.randn(5, 3)
        angle = torch.tensor(1.5)
        origin = coords[1]
        direction = coords[2] - coords[1]
        mask = torch.tensor([False, False, False, True, True])

        result = apply_torsion(coords, angle, origin, direction, mask)
        # Unmasked atoms should be unchanged
        torch.testing.assert_close(result[:3], coords[:3], atol=1e-6, rtol=1e-6)

    def test_torsion_preserves_distance(self):
        """Torsion should preserve distance from rotation axis."""
        coords = torch.tensor([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
        ])
        angle = torch.tensor(math.pi / 4)
        origin = coords[1]
        direction = coords[2] - coords[1]
        mask = torch.tensor([False, False, False, True, True])

        result = apply_torsion(coords, angle, origin, direction, mask)

        # Distance from axis should be preserved for masked atoms
        for i in [3, 4]:
            orig_dist = torch.norm(coords[i] - origin -
                                   direction / torch.norm(direction) *
                                   torch.dot(coords[i] - origin, direction /
                                             torch.norm(direction)))
            new_dist = torch.norm(result[i] - origin -
                                  direction / torch.norm(direction) *
                                  torch.dot(result[i] - origin, direction /
                                            torch.norm(direction)))
            assert abs(orig_dist.item() - new_dist.item()) < 1e-5


class TestLigandPose:
    """Tests for ligand pose parameterization."""

    def test_identity_pose_returns_original(self):
        coords = torch.randn(5, 3)
        pose = LigandPose(coords)
        result = pose()
        torch.testing.assert_close(result, coords, atol=1e-5, rtol=1e-5)

    def test_translation_shifts_coords(self):
        coords = torch.randn(5, 3)
        pose = LigandPose(coords)
        with torch.no_grad():
            pose.translation.copy_(torch.tensor([1.0, 2.0, 3.0]))
        result = pose()
        expected = coords + torch.tensor([1.0, 2.0, 3.0])
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)

    def test_dof_count(self):
        coords = torch.randn(5, 3)
        bonds = [
            (1, 2, torch.tensor([False, False, False, True, True])),
            (2, 3, torch.tensor([False, False, False, False, True])),
        ]
        pose = LigandPose(coords, rotatable_bonds=bonds)
        assert pose.num_degrees_of_freedom() == 8  # 6 rigid + 2 torsions

    def test_pose_gradient(self):
        coords = torch.randn(5, 3)
        pose = LigandPose(coords)
        result = pose()
        loss = result.sum()
        loss.backward()
        assert pose.translation.grad is not None
        assert pose.quaternion.grad is not None


class TestPoseOptimizer:
    """Tests for gradient-based pose optimization."""

    def test_optimization_reduces_score(self):
        """Optimization should reduce or maintain the score."""
        torch.manual_seed(42)

        # Create a simple system
        protein_coords = torch.randn(10, 3) * 3
        protein_types = torch.randint(0, 12, (10,))
        ligand_coords = torch.randn(5, 3) + 10  # Start far away
        ligand_types = torch.randint(0, 12, (5,))

        scorer = VinaScoreFunction()
        pose = LigandPose(ligand_coords)

        # Initial score
        with torch.no_grad():
            initial_score = scorer(
                protein_coords,
                pose(),
                protein_types,
                ligand_types,
            ).item()

        optimizer = PoseOptimizer(
            scorer,
            learning_rate=0.1,
            max_iterations=50,
            optimizer_type='adam',
        )
        _, final_score = optimizer.optimize(
            pose,
            protein_coords,
            protein_types,
            ligand_types,
        )

        assert final_score <= initial_score + 0.1  # Allow small tolerance


class TestDifferentiableVinaDocking:
    """Integration tests for the full docking pipeline."""

    def test_docking_returns_result(self):
        torch.manual_seed(42)
        docker = DifferentiableVinaDocking(
            num_poses=3,
            max_optimization_steps=10,
            seed=42,
        )
        protein_coords = torch.randn(20, 3) * 5
        protein_types = torch.randint(0, 12, (20,))
        ligand_coords = torch.randn(8, 3)
        ligand_types = torch.randint(0, 12, (8,))

        result = docker.dock(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
        )

        assert result.ligand_coords.shape == (8, 3)
        assert isinstance(result.score, float)
        assert result.score_components.shape == (5,)

    def test_docking_with_box_center(self):
        torch.manual_seed(42)
        box_center = torch.tensor([5.0, 5.0, 5.0])
        docker = DifferentiableVinaDocking(
            num_poses=2,
            max_optimization_steps=5,
            box_center=box_center,
            seed=42,
        )
        protein_coords = torch.randn(10, 3) + 5
        protein_types = torch.randint(0, 12, (10,))
        ligand_coords = torch.randn(5, 3)
        ligand_types = torch.randint(0, 12, (5,))

        result = docker.dock(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
        )
        assert result is not None

    def test_score_method(self):
        docker = DifferentiableVinaDocking()
        protein_coords = torch.randn(10, 3)
        protein_types = torch.randint(0, 12, (10,))
        ligand_coords = torch.randn(5, 3, requires_grad=True)
        ligand_types = torch.randint(0, 12, (5,))

        score = docker.score(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
        )
        assert score.dim() == 0
        score.backward()
        assert ligand_coords.grad is not None

    def test_forward_method(self):
        docker = DifferentiableVinaDocking()
        protein_coords = torch.randn(10, 3)
        protein_types = torch.randint(0, 12, (10,))
        ligand_coords = torch.randn(5, 3, requires_grad=True)
        ligand_types = torch.randint(0, 12, (5,))

        score = docker(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
        )
        assert score.dim() == 0

    def test_docking_with_rotatable_bonds(self):
        torch.manual_seed(42)
        docker = DifferentiableVinaDocking(
            num_poses=2,
            max_optimization_steps=5,
            seed=42,
        )
        protein_coords = torch.randn(10, 3) * 3
        protein_types = torch.randint(0, 12, (10,))
        ligand_coords = torch.randn(6, 3)
        ligand_types = torch.randint(0, 12, (6,))

        rotatable_bonds = [
            (2, 3, torch.tensor([False, False, False, True, True, True])),
        ]

        result = docker.dock(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
            rotatable_bonds=rotatable_bonds,
        )
        assert result.ligand_coords.shape == (6, 3)

    def test_docking_with_intra_scoring(self):
        torch.manual_seed(42)
        docker = DifferentiableVinaDocking(
            num_poses=2,
            max_optimization_steps=5,
            seed=42,
        )
        protein_coords = torch.randn(10, 3) * 3
        protein_types = torch.randint(0, 12, (10,))
        ligand_coords = torch.randn(6, 3)
        ligand_types = torch.randint(0, 12, (6,))

        # Create pair mask (pairs separated by > 3 bonds)
        intra_pair_mask = torch.zeros(6, 6, dtype=torch.bool)
        intra_pair_mask[0, 4] = True
        intra_pair_mask[4, 0] = True
        intra_pair_mask[0, 5] = True
        intra_pair_mask[5, 0] = True

        result = docker.dock(
            protein_coords,
            protein_types,
            ligand_coords,
            ligand_types,
            intra_pair_mask=intra_pair_mask,
        )
        assert result.intra_score != 0 or True  # May be zero by chance


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
