"""
The two operations on a lattice with dislocations, as functions of the
library: inserting one more dislocation (`displace2`) and moving the one
inserted last (`move_dislocation`).

Both are thin layers over the code that was developed in
examples/article2026 and now lives in this package:

- `iterative.displace` -- one insertion, Eq. (30): the equation set (31) for
  the positions of the dislocations already there, then the line integrals
  that carry the atoms;
- `move.move_u` -- Eq. (30) between two states holding the SAME dislocations,
  the cut being the segment the dislocation sweeps (variant II of #W-2).

`displace2` adds what the scripts of the examples did around `displace`:
the settings they all share, the length of the cut, the bonds of the new
lattice, and the case of a dislocation put on a core that is already
occupied, which is handled as 2_dislocations_merge.py handles d_1 + d_2.
"""
import dataclasses
import warnings
from typing import List, Optional

import numpy as np

import wurtzite as wzt
from wurtzite.dislocations.gpu import d2h
from wurtzite.dislocations import iterative as _it
from wurtzite.dislocations import move as _mv

# How close [A] a new dislocation has to be put to one already there to be
# taken as going into the SAME core.
EPSILON = 0.1


@dataclasses.dataclass
class Insertion:
    """
    A lattice with dislocations, and how its last dislocation got there --
    what `displace2` and `move_dislocation` return, and what they take to go
    on from (`crystal` and `dislocations` for the next insertion, the whole
    object for a move).

    Everything is in the global frame of the crystal.
    """
    # The lattice with all the dislocations in, bonds recomputed.
    crystal: "wzt.model.Crystal"
    # The dislocations as they stand in `crystal`, in the order of insertion.
    dislocations: List["wzt.model.DislocationDef"]
    # The same, as the DislocationsState the fields are evaluated from.
    state: "_it.DislocationsState"
    # One polyline (n, 3) per dislocation: its cut, carried into `crystal`.
    # Display only. An entry is None if the cut of that dislocation is not
    # known (`displace2` called without the `glide_planes` of the lattice it
    # started from).
    glide_planes: list
    # Displacement of the atoms of the lattice this operation started from.
    u: np.ndarray
    # The lattice and the dislocations BEFORE the last dislocation went in.
    crystal_before: "wzt.model.Crystal"
    dislocations_before: List["wzt.model.DislocationDef"]
    # The last dislocation as it was defined (Miller b), at the position it
    # was finally put at.
    d_n: "wzt.model.DislocationDef"
    # Index of the dislocation whose core the last one was put into, if any.
    merged_with: Optional[int] = None
    # The log of the underlying `iterative.displace` call.
    log: "_it.DisplacementLog" = None
    # The solver settings used, reused by `move_dislocation`.
    settings: dict = dataclasses.field(default_factory=dict)
    # Free-form numbers about the operation (passes, gaps, warnings).
    info: dict = dataclasses.field(default_factory=dict)


def _xy(d):
    return np.asarray(d2h(d.position), dtype=float).ravel()[:2]


def default_glide_plane_margin(crystal, position):
    """The cut is traced over a fixed distance from the core, so it has to
    reach past the crystal: the farthest corner plus 5 A."""
    xy = np.asarray(crystal.coordinates, dtype=float)[:, :2]
    corners = np.asarray([[x, y] for x in (xy[:, 0].min(), xy[:, 0].max())
                          for y in (xy[:, 1].min(), xy[:, 1].max())])
    p = np.asarray(position, dtype=float).ravel()[:2]
    return 5.0 + float(np.linalg.norm(corners - p[None], axis=1).max())


def coincident_with(dislocations, position, epsilon=EPSILON):
    """Index of the dislocation of `dislocations` whose core is within
    `epsilon` [A] of `position` (the nearest one), or None."""
    p = np.asarray(position, dtype=float).ravel()[:2]
    best, best_d = None, None
    for i, d in enumerate(dislocations):
        dist = float(np.linalg.norm(_xy(d) - p))
        if dist <= epsilon and (best is None or dist < best_d):
            best, best_d = i, dist
    return best


# Two atoms closer than this [A]: the operation has collapsed the lattice.
MIN_ATOM_DISTANCE = 0.5


def _check_lattice(crystal, info):
    """Puts the smallest interatomic distance into `info` and warns if the
    atoms have been collapsed onto each other."""
    from scipy.spatial import cKDTree
    c = np.asarray(crystal.coordinates, dtype=float)
    if len(c) < 2 or not np.all(np.isfinite(c)):
        return
    dist, _ = cKDTree(c).query(c, k=2)
    closest = float(dist[:, 1].min())
    info["min_distance"] = closest
    if closest < MIN_ATOM_DISTANCE:
        msg = (f"{int(np.sum(dist[:, 1] < MIN_ATOM_DISTANCE))} atoms ended up "
               f"closer than {MIN_ATOM_DISTANCE} A to another atom (closest "
               f"pair {closest:.3f} A): the lattice has collapsed there. Try "
               "another position of the core.")
        warnings.warn(msg)
        info["warning"] = (info["warning"] + " " + msg
                           if "warning" in info else msg)


def _carry(plane, crystal, u, other_cuts):
    """A cut carried by the displacement `u` of the atoms of `crystal`,
    vertices that come out not finite dropped."""
    p = np.asarray(d2h(_it.displace_glide_plane(
        plane, atoms_local=crystal.coordinates, u_atoms=u,
        other_cuts=other_cuts)), dtype=float)
    return p[np.all(np.isfinite(p), axis=1)]


def displace2(crystal, dislocations, d_n, epsilon=EPSILON, n_iters=20,
              n_points=1000, method="newton", alpha=1.0, tol=1e-3,
              glide_plane_margin=None, bond_tolerance=0.77,
              position_tolerance=1e-2, max_position_passes=6,
              glide_planes=None, **kwargs):
    """
    Inserts the dislocation `d_n` into `crystal`, which already holds
    `dislocations`.

    :param crystal: the lattice as it is now (with `dislocations` in it).
    :param dislocations: the dislocations already inserted, as the previous
      insertion returned them (`Insertion.dislocations`); [] for a perfect
      lattice.
    :param d_n: the dislocation to insert, defined with a Miller `b`.
    :param epsilon: if `d_n` is put within this distance [A] of the core of a
      dislocation already there, it is inserted INTO that core, the way
      2_dislocations_merge.py inserts d_2 into the core of d_1:

      * it is put exactly on that core, and the two are left out of what the
        other feels (`coincident_tolerance` of `iterative.displace`): two
        dislocations on one core are one dislocation carrying b_1 + b_2;
      * its position is solved for -- the insertion is repeated with d_n put
        where the partner settled, x_n^{k+1} = x_partner(x_n^k), until the two
        cores are closer than `position_tolerance` or `max_position_passes`
        insertions have been spent;
      * it is cut along the same plane as the partner (the partner's
        `glide_plane_b`), unless `d_n.glide_plane_b` says otherwise. The pair
        closes up into the dislocation of b_1 + b_2 only if both are cut along
        the glide plane of that sum, which has to be decided when the FIRST of
        them is defined (glide_plane_b = b_1 + b_2). If neither has a
        `glide_plane_b`, d_n is cut along its own Burgers vector and a warning
        is issued: the lattice closes, but the two cuts leave the core in a
        worse shape than that of the single dislocation.
    :param n_iters, n_points, method, alpha, tol: the solver settings of
      `iterative.displace`; the defaults are those of the examples of the
      paper (6_dislocations_8.py).
    :param glide_plane_margin: length of the cut [A]; by default to past the
      farthest corner of the crystal.
    :param bond_tolerance: tolerance of `wurtzite.generate.update_bonds` for
      the bonds of the new lattice.
    :param glide_planes: the cuts of `dislocations` as they lie in `crystal`
      (`Insertion.glide_planes` of the previous insertion), to be carried into
      the new lattice for display. Without them the returned `glide_planes`
      hold the cut of `d_n` only, and None for the others.
    :param kwargs: passed on to `iterative.displace`.
    :return: `Insertion`. `info["min_distance"]` is the smallest distance
      between two atoms of the new lattice; a warning is issued (and put in
      `info["warning"]`) if it is below `MIN_ATOM_DISTANCE`, which means the
      insertion has collapsed atoms onto each other -- it happens for some
      positions of the core, typically on or next to an atom, and the result
      is then not usable.
    """
    dislocations = list(dislocations)
    position = np.asarray(d_n.position, dtype=float).ravel()
    partner = coincident_with(dislocations, position, epsilon)
    info = {}

    settings = dict(n_iters=n_iters, n_points=n_points, method=method,
                    alpha=alpha, tol=tol,
                    coincident_tolerance=kwargs.pop("coincident_tolerance",
                                                    epsilon),
                    **kwargs)

    def run(d):
        margin = glide_plane_margin
        if margin is None:
            margin = default_glide_plane_margin(crystal, d.position)
        return _it.displace(crystal=crystal, dislocations=dislocations, d_n=d,
                            glide_plane_margin=margin, **settings)

    if partner is None:
        log = run(d_n)
    else:
        gp_b = getattr(d_n, "glide_plane_b", None)
        if gp_b is None:
            gp_b = getattr(dislocations[partner], "glide_plane_b", None)
        if gp_b is None:
            msg = ("the dislocation is inserted into the core of "
                   f"dislocation {partner}, but neither has a glide_plane_b: "
                   "each is cut along its own Burgers vector. For the pair to "
                   "come out as the single dislocation of b_1 + b_2, define "
                   "the first of them with glide_plane_b = b_1 + b_2.")
            warnings.warn(msg)
            info["warning"] = msg
        x = _xy(dislocations[partner])
        z = float(position[2]) if position.size > 2 else 0.0
        for k in range(max_position_passes):
            d_n = dataclasses.replace(
                d_n, position=[float(x[0]), float(x[1]), z],
                glide_plane_b=gp_b)
            log = run(d_n)
            x_new = _xy(log.last_d_state.ds[partner])
            gap = float(np.linalg.norm(x_new - x))
            info.update(position_passes=k + 1, core_gap=gap)
            if gap < position_tolerance:
                break
            x = x_new

    u = np.asarray(d2h(log.last_u_atoms), dtype=float)
    new_crystal = wzt.generate.update_bonds(crystal.translate(u),
                                            tolerance=bond_tolerance)
    state = log.last_d_state
    info["convergence"] = list(log.convergence)
    _check_lattice(new_crystal, info)
    settings["bond_tolerance"] = bond_tolerance
    settings["glide_plane_margin"] = glide_plane_margin
    # Of log.last_glide_planes_displaced only the last entry -- the cut of
    # d_n -- is carried into the new lattice. The earlier cuts are material
    # lines of the lattice BEFORE this insertion and are carried by its
    # displacement, the cut d_n makes being kept out of the averaging (it is
    # what tears them), as 6_dislocations_8.py does.
    earlier = list(glide_planes) if glide_planes is not None else []
    earlier = (earlier + [None] * len(dislocations))[:len(dislocations)]
    new_cut = log.last_glide_planes[-1]
    planes = [None if g is None else _carry(g, crystal, u, [new_cut])
              for g in earlier]
    planes.append(np.asarray(d2h(log.last_glide_planes_displaced[-1]),
                             dtype=float))
    return Insertion(
        crystal=new_crystal, dislocations=list(state.ds), state=state,
        glide_planes=planes,
        u=u, crystal_before=crystal, dislocations_before=dislocations,
        d_n=d_n, merged_with=partner, log=log, settings=settings, info=info)


def move_dislocation(insertion, new_position, x_o=None, x_o_distance=8.0,
                     glide_tolerance=1e-2):
    """
    Moves the dislocation inserted last from where it stands, A, to
    `new_position`, B, in one step: Eq. (30) between the state with the
    dislocation at A and the state with it at B, cut along the segment A-B
    (`move.move_u`; variant II of #W-2, the approach of
    examples/article2026/revert/move_series.py).

    The state with the dislocation at B -- where the OTHER dislocations stand
    then -- comes from the equation set (31), solved for the insertion of the
    dislocation at B into the lattice it was originally inserted into
    (positions only, no atoms).

    The segment carries the Burgers vector of the dislocation, so B has to lie
    on its glide line through A (B - A parallel to b); otherwise the move is a
    climb, a strip of area |b x (B - A)| is left empty or doubly occupied and
    the lattice does not close. This is checked and warned about, not
    enforced.

    A move by less than about one Burgers vector, i.e. with the cores of this
    dislocation and of the one it shared a core with closer than |b|, is not
    reliable: the equation set (31) does not settle there.

    :param insertion: what `displace2` (or a previous `move_dislocation`)
      returned.
    :param new_position: B, global (x, y[, z]).
    :param x_o: the point that does not move, global (x, y). By default
      `x_o_distance` [A] from A on the side opposite to the move -- away from
      both cores and off the segment.
    :return: `Insertion`, with `crystal_before`/`dislocations_before` still
      those of the original insertion, so that it can be moved again.
    """
    s = dict(insertion.settings)
    bond_tolerance = s.pop("bond_tolerance", 0.77)
    margin = s.pop("glide_plane_margin", None)
    n_points = s.get("n_points", 1000)

    d_here = insertion.state.ds[-1]
    a = _xy(d_here)
    b_pos = np.asarray(new_position, dtype=float).ravel()
    ab = b_pos[:2] - a
    length = float(np.linalg.norm(ab))
    if length == 0.0:
        raise ValueError("the dislocation is already there")
    e_ab = ab / length
    info = {}

    b_dir = np.asarray(d2h(d_here.b), dtype=float).ravel()[:2]
    b_dir = b_dir / np.linalg.norm(b_dir)
    off_line = abs(float(b_dir[0] * ab[1] - b_dir[1] * ab[0]))
    info["off_glide_line"] = off_line
    if off_line > glide_tolerance:
        msg = (f"B is {off_line:.3f} A off the glide line of the dislocation "
               "through A: the move is not a pure glide and the lattice will "
               "not close along A-B.")
        warnings.warn(msg)
        info["warning"] = msg

    if x_o is None:
        x_o = a - x_o_distance * e_ab
    x_o = np.asarray(x_o, dtype=float).ravel()[:2]
    info["x_o"] = x_o.tolist()

    z = float(np.asarray(insertion.d_n.position, dtype=float).ravel()[2])
    d_moved = dataclasses.replace(
        insertion.d_n, position=[float(b_pos[0]), float(b_pos[1]), z],
        glide_plane_b=None)
    if margin is None:
        margin = default_glide_plane_margin(insertion.crystal_before,
                                            d_moved.position)
    log = _it.displace(
        crystal=insertion.crystal_before,
        dislocations=list(insertion.dislocations_before), d_n=d_moved,
        glide_plane_margin=margin, skip_atoms=True, **s)
    state_after = log.last_d_state

    u, aux = _mv.move_u(insertion.crystal, insertion.state, state_after,
                        d_moved, a, n_points=n_points, x_o=x_o)
    u = np.asarray(u, dtype=float)
    crystal = wzt.generate.update_bonds(insertion.crystal.translate(u),
                                        tolerance=bond_tolerance)
    info["torn_bonds"] = int(len(aux["torn_bonds"]))
    _check_lattice(crystal, info)

    # The cuts as they lie after the move: every cut is carried by the
    # displacement; that of the moved dislocation is followed by the segment
    # from its old core to the new one.
    seg = np.asarray([[a[0], a[1], 0.0], [b_pos[0], b_pos[1], 0.0]])
    planes = [None if p is None else _carry(p, insertion.crystal, u, [seg])
              for p in insertion.glide_planes]
    if planes and planes[-1] is not None:
        end = planes[-1][-1]
        planes[-1] = np.vstack([planes[-1], np.linspace(
            end, np.asarray([b_pos[0], b_pos[1], end[2]]), 50)])

    return Insertion(
        crystal=crystal, dislocations=list(state_after.ds), state=state_after,
        glide_planes=planes, u=u, crystal_before=insertion.crystal_before,
        dislocations_before=list(insertion.dislocations_before), d_n=d_moved,
        merged_with=None, log=log, settings=dict(insertion.settings),
        info=info)
