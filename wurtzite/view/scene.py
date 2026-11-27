"""
The 3D display: the lattice with its dislocations as plain JSON-able data,
from which the browser side (static/view3d.js, vtk.js) builds the scene.
"""
import numpy as np
import matplotlib.colors

import wurtzite.visualization as _vis
from wurtzite.definitions import get_atom_by_number
from wurtzite.dislocations.glide_planes import clip_glide_plane


def _round(a, digits=4):
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def _rgb(color):
    return [round(float(c), 4) for c in matplotlib.colors.to_rgb(color)]


def build_scene(crystal, dislocations=(), glide_planes=None, plane_z=0.0,
                tee_scale=0.5):
    """
    :return: dict
      - atoms: [[x, y, z], ...]
      - species: one entry per chemical element: number, symbol, radius (van
        der Waals) [A], color [r, g, b], indices (into `atoms`)
      - bonds: [[i, j], ...]
      - dislocations: label, color, position, b; `line` -- the dislocation
        line through the crystal; `tee` -- the two strokes of the tee symbol,
        in the plane z = plane_z; `glide_plane` -- the pieces of its cut
      - bounds: [xmin, xmax, ymin, ymax, zmin, zmax]; center; plane_z
    """
    if crystal is None or len(crystal.coordinates) == 0:
        return dict(empty=True, atoms=[], species=[], bonds=[],
                    dislocations=[], bounds=[0, 1, 0, 1, 0, 1],
                    center=[0.5, 0.5, 0.5], plane_z=float(plane_z))
    coords = np.asarray(crystal.coordinates, dtype=float)
    numbers = np.asarray(crystal.atomic_number).astype(int)
    species = []
    for nr in sorted(set(numbers.tolist())):
        species.append(dict(
            number=int(nr), symbol=get_atom_by_number(nr).symbol,
            radius=float(_vis.get_vdw_radius(nr)),
            color=[round(float(c), 4) for c in _vis.get_atom_color_rgb(nr)],
            indices=np.nonzero(numbers == nr)[0].tolist()))
    bonds = np.asarray(crystal.bonds, dtype=int).reshape(-1, 2)
    lo, hi = coords.min(axis=0), coords.max(axis=0)

    ds = []
    dislocations = list(dislocations or [])
    cores = [np.asarray(d.position, dtype=float).ravel()[:2]
             for d in dislocations]
    for i, d in enumerate(dislocations):
        x, y = cores[i]
        b = np.asarray(d.b, dtype=float).ravel()
        b2 = b[:2] * tee_scale
        half_plane = getattr(d, "half_plane", None)
        if half_plane is None:
            stem = np.asarray([-b2[1], b2[0]])
        else:
            stem = np.asarray(half_plane, dtype=float).ravel()[:2] * tee_scale
        z = float(plane_z)
        pieces = []
        if glide_planes is not None and i < len(glide_planes) \
                and glide_planes[i] is not None and len(glide_planes[i]) > 1:
            for piece in clip_glide_plane(glide_planes[i], coords, cores,
                                          core_radius=1.0):
                p = np.asarray(piece, dtype=float)
                p = p[np.all(np.isfinite(p[:, :2]), axis=1)]
                if len(p) < 2:
                    continue
                p = np.column_stack([p[:, 0], p[:, 1], np.full(len(p), z)])
                pieces.append(_round(p))
        ds.append(dict(
            label=str(d.label), color=_rgb(d.color),
            position=_round([x, y, z]), b=_round(b),
            line=_round([[x, y, lo[2] - 1.0], [x, y, hi[2] + 1.0]]),
            tee=[_round([[x - b2[0], y - b2[1], z], [x + b2[0], y + b2[1], z]]),
                 _round([[x, y, z], [x + stem[0], y + stem[1], z]])],
            glide_plane=pieces))
    return dict(
        empty=False, atoms=_round(coords), species=species,
        bonds=bonds.tolist(), dislocations=ds,
        bounds=_round([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]),
        center=_round((lo + hi) / 2.0), plane_z=float(plane_z))
