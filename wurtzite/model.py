import math
from dataclasses import dataclass
import dataclasses
from typing import Tuple, Union, List, Sequence

import numpy as np
from wurtzite.definitions import get_atoms_by_symbols, UnitCellDef


@dataclass(frozen=True)
class Atom:
    id: int
    atomic_number: int
    coordinates: Union[Tuple[float, float, float], np.ndarray]


@dataclass(frozen=True)
class Bond:
    """
    Undirected edge between two atoms.

    id is the id of the bond.

    a_id and b_id are the atom indices.
    """
    id: int
    a_id: int
    b_id: int


@dataclass(frozen=True)
class Molecule:
    """
    An instance Molecule.
    The molecule contains information about the physical arrangement
    of atoms (coordinates), types of atoms (currently by atomic number)
    and bonds (the complete graph).

    The distances are assumed to be in Angstroms [A].

    :param atomic_number: a list of atomic numbers  (number of atoms, )
    :param coordinates: a nd-array with dimensions: (number of atoms, 3), where
        3 are the coordinates (x, y, z) of i-th atom. [A]
    :param bonds: a list of connect atom pairs (a, b), where a and b are atom
        indices array (number of bonds, 2)
        """
    atomic_number: np.ndarray
    bonds: np.ndarray
    coordinates: np.ndarray

    @property
    def n_atoms(self):
        return len(self.atomic_number)

    @property
    def n_bonds(self):
        return self.bonds.shape[0]

    def get_atoms(self):
        for i in range(self.n_atoms):
            yield Atom(
                id=i,
                atomic_number=self.atomic_number[i],
                coordinates=self.coordinates[i]
            )

    def get_bonds(self):
        for i in range(self.n_bonds):
            yield Bond(id=i, a_id=self.bonds[i, 0], b_id=self.bonds[i, 1])

    def __add__(self, other: Union[Sequence[float], np.ndarray]):
        return self.translate(v=other)

    def translate(self, v: Union[Sequence[float], np.ndarray]):
        """
        Moves each atom by a given vector.
        """
        v = np.asarray(v).squeeze()
        if len(v.shape) > 2 or len(v.shape) == 0:
            raise ValueError("The input should be vector or matrix")
        elif len(v.shape) == 2:
            if v.shape != self.coordinates.shape:
                raise ValueError("The input vector should have the same "
                                 "dimensions as coordinates matrix.")
        elif len(v.shape) == 1:
            v = v.reshape(1, -1)
        new_coords = self.coordinates + v
        return dataclasses.replace(
            self,
            coordinates=new_coords
        )

    def remove_bonds(self, bonds_to_remove):
        """
        Removes bonds that are in the input set.
        """
        bonds_mask = np.array([b not in bonds_to_remove
                               for b in self.bonds])
        return dataclasses.replace(
            self,
            bonds=self.bonds[bonds_mask]
        )

    @staticmethod
    def _create(clazz, **kwargs):
        """
        Factory function for creating crystal.

        :param: symbols: a list of symbols to use
        """
        if "atomic_number" in kwargs and "symbol" in kwargs:
            raise ValueError("Exactly one of the following should be provided: "
                             "atomic_number, symbol.")
        if "atomic_number" in kwargs:
            return clazz(**kwargs)
        elif "symbol" in kwargs:
            symbol = kwargs["symbol"]
            kwargs.pop("symbol")
            atoms = get_atoms_by_symbols(symbol)
            numbers = [a.atomic_number for a in atoms]
            numbers = np.array(numbers)
            return clazz(atomic_number=numbers, **kwargs)
        else:
            raise ValueError("atomic_number or symbol is missing.")

    @staticmethod
    def create(**kwargs):
        return Molecule._create(Molecule, **kwargs)


@dataclass(frozen=True)
class Crystal(Molecule):
    """
    An instance of crystal.

    The crystal is a molecule with defined CrystalCell.

    :param atomic_number: a list of atomic numbers  (number of atoms, )
    :param coordinates: a nd-array with dimensions: (number of atoms, 3), where
        3 are the coordinates (x, y, z) of i-th atom. [A]
    :param bonds: a list of connect atom pairs (a, b), where
        a and b are atom indices array (number of bonds, 2)
    """
    cell: UnitCellDef

    @staticmethod
    def create(**kwargs):
        return Molecule._create(clazz=Crystal, **kwargs)

    def __post_init__(self):
        if not (self.atomic_number.shape[0] == self.coordinates.shape[0]):
            raise ValueError("Atomic number and coordinate arrays "
                             "should have the same size for "
                             "for the first dimension.")


@dataclass(frozen=True)
class DislocationDef:
    b: np.ndarray
    position: np.ndarray
    plane: tuple
    label: str = "d"
    color: str = "brown"
    # Miller indices of the direction whose glide plane this dislocation is to
    # be cut along, when that is NOT the direction of its own Burgers vector.
    # `dislocations.displace()` builds the local frame of an insertion from the
    # Burgers vector of the dislocation being inserted, and the cut is traced
    # from the core along the -OX axis of that frame, i.e. along -b. Setting
    # this field builds the frame from the given direction instead: the
    # elemental field is still the field of `b` (it is rotated into the frame),
    # but the lattice is torn along the glide plane of this direction.
    #
    # It is what lets two dislocations sharing one core come out as the single
    # dislocation their Burgers vectors add up to: their fields superpose to
    # the field of b_1 + b_2 wherever they are put, but unless both are cut
    # along the glide plane of b_1 + b_2 the lattice is torn along two
    # different planes and the pair does not close up. See
    # 2_dislocations_merge.py.
    glide_plane_b: np.ndarray = None
    # Which line stands for the glide plane of this dislocation in the figures:
    # "traced" -- the cut as the ODE of Eq. (29) traces it; "midpoints" -- the
    # polyline through the midpoints of the bonds that cut crosses, which
    # follows the deformed lattice without any integration (see
    # examples/article2026/glide_planes.py). Presentation only, like `label`
    # and `color`; None leaves the choice to the drawing script.
    glide_plane_line: str = None
    # Direction of the trace of the extra half-plane in the CURRENT (deformed)
    # configuration. The half-plane is a material plane, so its trace is carried
    # by the distortion field F and is perpendicular to b only in the reference
    # lattice. Set by dislocations.displace(); used for drawing the tee symbol.
    half_plane: np.ndarray = None
    # Direction of the Burgers vector in the REFERENCE (perfect) lattice. Unlike
    # `b` it is never transformed by F -- it only follows changes of coordinate
    # frame -- so `half_plane` can be recomputed from the current total
    # distortion at every insertion instead of accumulating it.
    b_ref: np.ndarray = None
    # F_SigmaN(x_d) of Appendix D -- the total distortion the OTHER dislocations
    # of the state impose at this one's core (its own field is excluded). Eq.
    # (35) pushes this dislocation's elemental field forward by it. Set by
    # dislocations.rotate_dislocation(); None means the identity.
    F_sigma: np.ndarray = None
    # (b_e, b_z) [A]: the edge and screw components of the Burgers vector, i.e.
    # the b of the elemental field of Eq. (18), read ONCE from the Miller
    # indices this dislocation was defined with.
    #
    # They cannot be recovered from `b` later on. `b` starts as Miller indices,
    # but from the first rotation on it is a CARTESIAN direction (that is how
    # dislocations.calculate_rotation_matrix_for_vector reads it), carrying no
    # length -- rotate_dislocation rescales it to the norm it came in with.
    # Reading such a `b` through cell.to_cartesian_indices again, as
    # utils.get_be_bz does, is a Miller reading of a Cartesian vector: it gives
    # 3.18 A only for a b along a_1, and 2.36-3.82 A elsewhere, so the elemental
    # field of every dislocation NOT lying along OX in the frame at hand came
    # out mis-scaled by up to 20%. Set by dislocations.displace().
    be_bz: tuple = None
    # (b_e, b_z) [A] as the dislocation was DEFINED, kept untouched for good.
    # `be_bz` above is what the elemental field of Eq. (18) is actually built
    # with, and dislocations.USE_LATTICE_BURGERS_CORRECTION rewrites it at
    # every rotation so that the field of Eq. (22) encircles the lattice
    # translation. That correction has to be recomputed from the DEFINED value
    # each time and not from the last corrected one, or it compounds over the
    # passes of _settle_f_sigma -- hence this second copy. Set by
    # dislocations.displace() beside `be_bz`.
    be_bz_ref: tuple = None
