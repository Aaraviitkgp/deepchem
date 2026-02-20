"""Vina atom type definitions and utilities for differentiable docking.

This module defines the atom types used by the AutoDock Vina scoring
function and provides utilities for assigning types to atoms from
molecular structures.

References
----------
.. [1] Trott, O., & Olson, A. J. (2010). AutoDock Vina: improving the
   speed and accuracy of docking with a new scoring function, efficient
   optimization, and multithreading. Journal of computational chemistry,
   31(2), 455-461.
"""

from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import torch


class VinaAtomType(IntEnum):
    """Atom types used in the Vina scoring function.

    These correspond to the atom types defined in the original AutoDock Vina
    implementation. Each type encodes element identity and chemical
    environment information relevant to the scoring function terms.
    """
    C_H = 0  # Hydrophobic carbon
    C_P = 1  # Non-hydrophobic carbon (polar)
    N_P = 2  # Polar nitrogen (donor/acceptor)
    N_D = 3  # Nitrogen hydrogen bond donor
    N_A = 4  # Nitrogen hydrogen bond acceptor
    N_DA = 5  # Nitrogen donor and acceptor
    O_P = 6  # Polar oxygen
    O_D = 7  # Oxygen hydrogen bond donor
    O_A = 8  # Oxygen hydrogen bond acceptor
    O_DA = 9  # Oxygen donor and acceptor
    S_P = 10  # Sulfur
    P_P = 11  # Phosphorus
    F_H = 12  # Fluorine (hydrophobic)
    Cl_H = 13  # Chlorine (hydrophobic)
    Br_H = 14  # Bromine (hydrophobic)
    I_H = 15  # Iodine (hydrophobic)
    Met_D = 16  # Metal donor
    NUM_TYPES = 17


# Van der Waals radii for each Vina atom type (Angstroms)
VINA_VDW_RADII: Dict[int, float] = {
    VinaAtomType.C_H: 1.9,
    VinaAtomType.C_P: 1.9,
    VinaAtomType.N_P: 1.8,
    VinaAtomType.N_D: 1.8,
    VinaAtomType.N_A: 1.8,
    VinaAtomType.N_DA: 1.8,
    VinaAtomType.O_P: 1.7,
    VinaAtomType.O_D: 1.7,
    VinaAtomType.O_A: 1.7,
    VinaAtomType.O_DA: 1.7,
    VinaAtomType.S_P: 2.0,
    VinaAtomType.P_P: 2.1,
    VinaAtomType.F_H: 1.5,
    VinaAtomType.Cl_H: 1.8,
    VinaAtomType.Br_H: 2.0,
    VinaAtomType.I_H: 2.2,
    VinaAtomType.Met_D: 1.2,
}

# Which atom types are hydrophobic
HYDROPHOBIC_TYPES = {
    VinaAtomType.C_H,
    VinaAtomType.F_H,
    VinaAtomType.Cl_H,
    VinaAtomType.Br_H,
    VinaAtomType.I_H,
}

# Which atom types can be hydrogen bond donors
HBOND_DONOR_TYPES = {
    VinaAtomType.N_D,
    VinaAtomType.N_DA,
    VinaAtomType.O_D,
    VinaAtomType.O_DA,
    VinaAtomType.Met_D,
}

# Which atom types can be hydrogen bond acceptors
HBOND_ACCEPTOR_TYPES = {
    VinaAtomType.N_A,
    VinaAtomType.N_DA,
    VinaAtomType.O_A,
    VinaAtomType.O_DA,
}

# Mapping from element symbol to possible Vina types
ELEMENT_TO_VINA_TYPES: Dict[str, List[int]] = {
    'C': [VinaAtomType.C_H, VinaAtomType.C_P],
    'N': [
        VinaAtomType.N_P, VinaAtomType.N_D, VinaAtomType.N_A, VinaAtomType.N_DA
    ],
    'O': [
        VinaAtomType.O_P, VinaAtomType.O_D, VinaAtomType.O_A, VinaAtomType.O_DA
    ],
    'S': [VinaAtomType.S_P],
    'P': [VinaAtomType.P_P],
    'F': [VinaAtomType.F_H],
    'Cl': [VinaAtomType.Cl_H],
    'Br': [VinaAtomType.Br_H],
    'I': [VinaAtomType.I_H],
}


def get_vdw_radius(atom_type: int) -> float:
    """Get the van der Waals radius for a Vina atom type.

    Parameters
    ----------
    atom_type : int
        A Vina atom type index from `VinaAtomType`.

    Returns
    -------
    float
        The van der Waals radius in Angstroms.

    Raises
    ------
    KeyError
        If atom_type is not a valid Vina atom type.
    """
    return VINA_VDW_RADII[atom_type]


def is_hydrophobic(atom_type: int) -> bool:
    """Check whether a Vina atom type is hydrophobic.

    Parameters
    ----------
    atom_type : int
        A Vina atom type index from `VinaAtomType`.

    Returns
    -------
    bool
        True if the atom type is hydrophobic.
    """
    return atom_type in HYDROPHOBIC_TYPES


def is_hbond_donor(atom_type: int) -> bool:
    """Check whether a Vina atom type can donate hydrogen bonds.

    Parameters
    ----------
    atom_type : int
        A Vina atom type index from `VinaAtomType`.

    Returns
    -------
    bool
        True if the atom type is a hydrogen bond donor.
    """
    return atom_type in HBOND_DONOR_TYPES


def is_hbond_acceptor(atom_type: int) -> bool:
    """Check whether a Vina atom type can accept hydrogen bonds.

    Parameters
    ----------
    atom_type : int
        A Vina atom type index from `VinaAtomType`.

    Returns
    -------
    bool
        True if the atom type is a hydrogen bond acceptor.
    """
    return atom_type in HBOND_ACCEPTOR_TYPES


def assign_vina_type_from_element(
    element: str,
    is_donor: bool = False,
    is_acceptor: bool = False,
    is_hydrophobic_env: bool = False,
) -> int:
    """Assign a Vina atom type based on element and chemical environment.

    Parameters
    ----------
    element : str
        Element symbol (e.g., 'C', 'N', 'O').
    is_donor : bool, default False
        Whether this atom can donate a hydrogen bond.
    is_acceptor : bool, default False
        Whether this atom can accept a hydrogen bond.
    is_hydrophobic_env : bool, default False
        Whether this atom is in a hydrophobic environment
        (relevant for carbon).

    Returns
    -------
    int
        The assigned Vina atom type.

    Raises
    ------
    ValueError
        If the element is not supported.
    """
    element = element.strip()

    if element == 'C':
        return VinaAtomType.C_H if is_hydrophobic_env else VinaAtomType.C_P
    elif element == 'N':
        if is_donor and is_acceptor:
            return VinaAtomType.N_DA
        elif is_donor:
            return VinaAtomType.N_D
        elif is_acceptor:
            return VinaAtomType.N_A
        else:
            return VinaAtomType.N_P
    elif element == 'O':
        if is_donor and is_acceptor:
            return VinaAtomType.O_DA
        elif is_donor:
            return VinaAtomType.O_D
        elif is_acceptor:
            return VinaAtomType.O_A
        else:
            return VinaAtomType.O_P
    elif element == 'S':
        return VinaAtomType.S_P
    elif element == 'P':
        return VinaAtomType.P_P
    elif element == 'F':
        return VinaAtomType.F_H
    elif element == 'Cl':
        return VinaAtomType.Cl_H
    elif element == 'Br':
        return VinaAtomType.Br_H
    elif element == 'I':
        return VinaAtomType.I_H
    else:
        raise ValueError(
            f"Unsupported element '{element}' for Vina atom typing.")


def build_vdw_radii_tensor(
    atom_types: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a tensor of VDW radii from atom type indices.

    Parameters
    ----------
    atom_types : torch.Tensor
        Integer tensor of shape ``(N,)`` containing Vina atom type indices.
    device : torch.device, optional
        Device for the output tensor. Defaults to the device of
        ``atom_types``.

    Returns
    -------
    torch.Tensor
        Float tensor of shape ``(N,)`` with VDW radii in Angstroms.
    """
    if device is None:
        device = atom_types.device

    radii_lookup = torch.zeros(VinaAtomType.NUM_TYPES,
                               dtype=torch.float32,
                               device=device)
    for atype, radius in VINA_VDW_RADII.items():
        radii_lookup[atype] = radius

    return radii_lookup[atom_types.long()]


def build_hydrophobic_mask(
    atom_types: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a boolean mask indicating hydrophobic atoms.

    Parameters
    ----------
    atom_types : torch.Tensor
        Integer tensor of shape ``(N,)`` with Vina atom type indices.
    device : torch.device, optional
        Device for the output tensor.

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape ``(N,)`` that is True for hydrophobic types.
    """
    if device is None:
        device = atom_types.device

    mask_lookup = torch.zeros(VinaAtomType.NUM_TYPES,
                              dtype=torch.bool,
                              device=device)
    for atype in HYDROPHOBIC_TYPES:
        mask_lookup[atype] = True

    return mask_lookup[atom_types.long()]


def build_hbond_donor_mask(
    atom_types: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a boolean mask indicating hydrogen bond donor atoms.

    Parameters
    ----------
    atom_types : torch.Tensor
        Integer tensor of shape ``(N,)`` with Vina atom type indices.
    device : torch.device, optional
        Device for the output tensor.

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape ``(N,)`` that is True for donor types.
    """
    if device is None:
        device = atom_types.device

    mask_lookup = torch.zeros(VinaAtomType.NUM_TYPES,
                              dtype=torch.bool,
                              device=device)
    for atype in HBOND_DONOR_TYPES:
        mask_lookup[atype] = True

    return mask_lookup[atom_types.long()]


def build_hbond_acceptor_mask(
    atom_types: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Build a boolean mask indicating hydrogen bond acceptor atoms.

    Parameters
    ----------
    atom_types : torch.Tensor
        Integer tensor of shape ``(N,)`` with Vina atom type indices.
    device : torch.device, optional
        Device for the output tensor.

    Returns
    -------
    torch.Tensor
        Boolean tensor of shape ``(N,)`` that is True for acceptor types.
    """
    if device is None:
        device = atom_types.device

    mask_lookup = torch.zeros(VinaAtomType.NUM_TYPES,
                              dtype=torch.bool,
                              device=device)
    for atype in HBOND_ACCEPTOR_TYPES:
        mask_lookup[atype] = True

    return mask_lookup[atom_types.long()]
