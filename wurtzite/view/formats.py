"""
File formats of the editor.

`wurtzite.io` relies on openbabel, which is commented out there, so its
save()/load() do not work; the formats below are written directly. They are
the ones vecds reads and writes (.xyz, SYBYL .mol2) plus a JSON "session"
holding the lattice together with its dislocations.
"""
import dataclasses
import json

import numpy as np

import wurtzite.generate
from wurtzite.definitions import (
    get_atom_by_number, get_atom_by_symbol, get_cell_by_name,
)
from wurtzite.model import Crystal, DislocationDef

SESSION_FORMAT = "wurtzite.view/session"
SESSION_VERSION = 1


def _symbols(crystal):
    return [get_atom_by_number(int(n)).symbol for n in crystal.atomic_number]


def write_xyz(crystal, comment=""):
    lines = [str(len(crystal.coordinates)), comment.replace("\n", " ")]
    for s, (x, y, z) in zip(_symbols(crystal), crystal.coordinates):
        lines.append(f"{s:<3s} {x:15.8f} {y:15.8f} {z:15.8f}")
    return "\n".join(lines) + "\n"


def write_mol2(crystal, name="wurtzite"):
    bonds = np.asarray(crystal.bonds, dtype=int).reshape(-1, 2)
    lines = ["@<TRIPOS>MOLECULE", name,
             f" {len(crystal.coordinates)} {len(bonds)} 0 0 0",
             "SMALL", "NO_CHARGES", "", "@<TRIPOS>ATOM"]
    for i, (s, (x, y, z)) in enumerate(
            zip(_symbols(crystal), crystal.coordinates)):
        lines.append(f"{i + 1:7d} {s:<4s} {x:15.8f} {y:15.8f} {z:15.8f} "
                     f"{s:<4s} 1 UNL1 0.0")
    lines.append("@<TRIPOS>BOND")
    for i, (a, b) in enumerate(bonds):
        lines.append(f"{i + 1:7d} {a + 1:6d} {b + 1:6d} 1")
    return "\n".join(lines) + "\n"


def read_xyz(text, cell, set_bonds=True):
    """
    An .xyz file as a Crystal. The format carries no unit cell, so the cell
    the Miller indices are to be read in has to be given.
    """
    if isinstance(cell, str):
        cell = get_cell_by_name(cell)
    lines = text.splitlines()
    try:
        n = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise ValueError("not an .xyz file: the first line should be the "
                         "number of atoms")
    rows = [line.split() for line in lines[2:] if line.strip()]
    if len(rows) < n:
        raise ValueError(f".xyz file: {n} atoms declared, {len(rows)} found")
    numbers, coords = [], []
    for row in rows[:n]:
        try:
            numbers.append(get_atom_by_symbol(row[0]).atomic_number)
            coords.append([float(v) for v in row[1:4]])
        except (KeyError, ValueError, IndexError):
            raise ValueError(f".xyz file: cannot read the line {row!r}")
        if len(coords[-1]) != 3:
            raise ValueError(f".xyz file: cannot read the line {row!r}")
    crystal = Crystal(atomic_number=np.asarray(numbers),
                      bonds=np.asarray([]),
                      coordinates=np.asarray(coords, dtype=float), cell=cell)
    if set_bonds:
        crystal = dataclasses.replace(
            crystal, bonds=wurtzite.generate.create_bonds(crystal))
    return crystal


def write(crystal, fmt, name="wurtzite"):
    """The lattice in the format `fmt` ("xyz" or "mol2"), as text."""
    if fmt == "xyz":
        return write_xyz(crystal, comment=name)
    if fmt == "mol2":
        return write_mol2(crystal, name=name)
    raise ValueError(f"unsupported lattice format: {fmt!r} "
                     "(supported: xyz, mol2)")


# -- session ----------------------------------------------------------------

def _plain(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    return np.asarray(value, dtype=float).tolist()


# Fields of DislocationDef kept as tuples; the others holding numbers are
# arrays.
_TUPLE_FIELDS = ("plane", "be_bz", "be_bz_ref")


def dislocation_to_dict(d):
    return {f.name: _plain(getattr(d, f.name))
            for f in dataclasses.fields(DislocationDef)}


def dislocation_from_dict(data):
    kwargs = {}
    for f in dataclasses.fields(DislocationDef):
        if f.name not in data:
            continue
        value = data[f.name]
        if isinstance(value, list):
            value = (tuple(value) if f.name in _TUPLE_FIELDS
                     else np.asarray(value, dtype=float))
        kwargs[f.name] = value
    return DislocationDef(**kwargs)


def crystal_to_dict(crystal):
    return dict(
        cell=crystal.cell.name,
        atomic_number=np.asarray(crystal.atomic_number).astype(int).tolist(),
        coordinates=np.asarray(crystal.coordinates, dtype=float).tolist(),
        bonds=np.asarray(crystal.bonds, dtype=int).reshape(-1, 2).tolist())


def crystal_from_dict(data):
    return Crystal(
        atomic_number=np.asarray(data["atomic_number"], dtype=int),
        coordinates=np.asarray(data["coordinates"],
                               dtype=float).reshape(-1, 3),
        bonds=[tuple(b) for b in data["bonds"]],
        cell=get_cell_by_name(data["cell"]))


def write_session(crystal, dislocations=(), glide_planes=None, definitions=(),
                  name="", extra=None):
    """
    The lattice with its dislocations as JSON text: enough to display it and
    to insert further dislocations into it (`displace2(crystal, dislocations,
    d_new)`), but not to move the last one -- that takes the whole `Insertion`.
    """
    data = dict(
        format=SESSION_FORMAT, version=SESSION_VERSION, name=name,
        crystal=crystal_to_dict(crystal),
        dislocations=[dislocation_to_dict(d) for d in dislocations],
        glide_planes=[None if p is None else np.asarray(p, float).tolist()
                      for p in (glide_planes or [])],
        definitions=list(definitions))
    if extra:
        data.update(extra)
    return json.dumps(data)


def read_session(text):
    """:return: dict(crystal, dislocations, glide_planes, definitions, name)"""
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"not a session file: {e}")
    if not isinstance(data, dict) or data.get("format") != SESSION_FORMAT:
        raise ValueError("not a wurtzite.view session file")
    if data.get("version", 0) > SESSION_VERSION:
        raise ValueError("the session file comes from a newer version")
    return dict(
        crystal=crystal_from_dict(data["crystal"]),
        dislocations=[dislocation_from_dict(d)
                      for d in data.get("dislocations", [])],
        glide_planes=[None if p is None else np.asarray(p, dtype=float)
                      for p in data.get("glide_planes", [])],
        definitions=list(data.get("definitions", [])),
        name=data.get("name", ""),
        plane_z=float(data.get("plane_z", 0.0)))
