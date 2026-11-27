"""
Moving an inserted dislocation from A to B in one step: Eq. (30) between two
states that hold the SAME dislocations, cut along the segment A-B.

Removing d_k from A is inserting -b_k at A (beta is linear in b, so
F_{Sigma_N + (-b_k)} = F_{Sigma_N - d_k}), and putting it back at B is
inserting +b_k there. Done together, the pair -b_k at A, +b_k at B is a
dipole, and the cuts of its two halves cancel everywhere except on the
segment between the cores: the only material that slips is the strip swept
by the dislocation on its way from A to B. That is the glide of d_k, and the
map from the state before the move, Sigma, to the one after it, Sigma', is

    x = \\int_{x_o}^{\\hat x} F'_{\\Sigma'} F_{\\Sigma}^{-1} d\\hat l + x_o      (30m)

which is Eq. (30) term for term, with Sigma_N -> Sigma and Sigma_{N+1} ->
Sigma'. Insertion, removal (30') and move are one equation, between different
pairs of states and with a different cut:

                 | state before | state after       | cut (paths may not cross)
    -------------+--------------+-------------------+---------------------------
    insert  (30) | Sigma_N      | Sigma_N + d       | ray from the new core
    remove (30') | Sigma_N + d  | Sigma_N           | the same material ray
    move   (30m) | Sigma        | Sigma' (d at B)   | segment A-B

Why the segment is enough: Sigma and Sigma' differ only by d_k standing at A
or at B, so the map x(\\hat x) jumps by +-b_k around A alone and around B
alone, and not at all around the two together. Two paths from x_o to the
same atom that do not cross A-B enclose either both ends or neither, so the
integral does not depend on the path -- the cuts of every other dislocation
are material surfaces present in both states and are crossed freely, as they
are in the forward insertion.

What this does to the merged pair of 2_dislocations_merge.py: there d_1 and
d_2 share the core A and are both cut along the 180 deg plane of their sum.
After the move d_2's cut is the segment B-A followed by that same 180 deg ray,
so the ray still carries b_1 + b_2 = [-1 0 0], which lies in it (pure glide,
nothing opens), and the segment carries b_2, which lies along it (b_2 points
at 120 deg, the move goes at -60 deg). The lattice stays closed without d_1
being re-cut.

Frame: centred at B, OX along b_k, so the segment is [0, |AB|] on the OX
axis. x_o, the point taken not to move, is put on that axis |b_k|/2 past B,
off the segment -- the analogue of the x_o = (|b|/2, 0, 0) of Eq. (18) for an
insertion. Any other point off the segment only changes the result by a
rigid translation.

The positions of the dislocations that stay are those of Sigma', which comes
from the equation set (31) solved by `displace` for the insertion of d_k at B
into the state without it (skip_atoms=True: the positions only, no atoms).
That is the same set of equations: the field d_k exerts at the other cores
is the field of d_k at B whichever way d_k got there.
"""
import numpy as np

from wurtzite.dislocations.gpu import xp, d2h, h2d
from wurtzite.dislocations.frames import MillerIndices
from wurtzite.dislocations.paths import interpolate_path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from wurtzite.dislocations import iterative as dsl


def _local(miller, state):
    return dsl.DislocationsState(
        ds=[miller.preprocess_dislocation(d) for d in state.ds],
        ds_rt=state.ds_rt,
    )


def _segments_cross(p1, p2, q1, q2):
    """Do segments p1-p2 (arrays (n, 2)) cross the single segment q1-q2?"""
    def orient(a, b, c):
        return np.sign((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                       - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))
    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    return (o1 != o2) & (o3 != o4)


def move_u(crystal_before, state_before, state_after, d_frame, a_point,
           n_points=1000, x_o=None):
    """
    The displacement that carries the atoms of `crystal_before` (state
    `state_before`, d_k at A) into the state `state_after` (d_k at B), Eq. (30m).

    :param crystal_before: the lattice before the move, with its bonds -- the
      paths run through its bond graph.
    :param state_before: Sigma, global frame.
    :param state_after: Sigma', global frame.
    :param d_frame: a DislocationDef of d_k at B, Miller b -- fixes the frame.
    :param a_point: A, the core d_k leaves, global (x, y).
    :param x_o: the point that does not move, global (x, y); by default
      |b_k|/2 past B on the axis of the move. Any point off the segment gives
      the same result up to a rigid translation, but near the cores the paths
      out of it run through the singular fields -- for a short segment the
      default lands there, so pass a point away from both cores.
    :return: (u, aux): u in the global frame, one row per atom.
    """
    miller = MillerIndices(crystal=crystal_before, dislocation=d_frame)
    s_before = _local(miller, state_before)
    s_after = _local(miller, state_after)
    atoms, paths, x_o, aux = paths_avoiding_segment(
        crystal_before, s_before, s_after, miller, a_point, n_points, x_o)

    # (30m): F_{Sigma'} at the image, F_{Sigma}^{-1} at the path.
    F1 = lambda y: dsl.get_F(points=y, crystal=crystal_before,
                             d_state=s_after, exclude_beta=set())
    F2 = lambda p: dsl.get_F_inv(points=p, crystal=crystal_before,
                                 d_state=s_before, exclude_beta=set())
    result = dsl.integrate_paths_euler_parallel(
        x0=h2d(x_o), path_points=paths, F1=F1, F2=F2)[:, -1, :]

    u_local = xp.zeros(atoms.shape)
    u_local[:, :2] = result - atoms[:, :2]
    return d2h(miller.postprocess(u_local)), aux


def paths_avoiding_segment(crystal_before, s_before, s_after, miller, a_point,
                           n_points=1000, x_o_global=None):
    """
    The integration paths of (30m): from x_o to every atom of
    `crystal_before`, through its bond graph, never across the segment A-B.
    The states are in the local frame of `miller` (centred at B, OX along
    b_k). Returns (atoms local, paths (n_atoms, n_points, 2), x_o, aux).
    """
    atoms = miller.preprocess(h2d(crystal_before.coordinates))
    xy = d2h(atoms)[:, :2]
    a_local = d2h(miller.preprocess(
        h2d(np.asarray([[a_point[0], a_point[1], 0.0]]))))[0, :2]
    b_local = np.zeros(2)
    seg = (b_local, a_local)

    # Bonds that cross the segment are the ones the slip tears; the paths may
    # not use them.
    bonds = np.asarray(d2h(crystal_before.bonds), dtype=int)
    crossing = _segments_cross(xy[bonds[:, 0]], xy[bonds[:, 1]],
                               seg[0][None], seg[1][None])
    kept_bonds = bonds[~crossing]

    be, _ = dsl.get_be_bz_of(crystal_before, s_after.ds[-1])
    # x_o on the axis of the move, |b|/2 past B, away from A.
    direction = a_local / np.linalg.norm(a_local)
    x_o = -0.5 * float(be) * direction
    if x_o_global is not None:
        x_o = d2h(miller.preprocess(h2d(np.asarray(
            [[x_o_global[0], x_o_global[1], 0.0]]))))[0, :2]

    energies = np.asarray(d2h(dsl.calculate_energies(
        l=crystal_before, d_state=s_before, local_coordinates=atoms)))

    # One Dijkstra from the atom nearest x_o to all atoms, vertex-weighted as
    # in get_integration_path_via_energy.
    n = len(xy)
    start = int(np.argmin(np.linalg.norm(xy - x_o[None], axis=1)))
    assert not _segments_cross(x_o[None], xy[start][None],
                               seg[0][None], seg[1][None])[0]
    row, col = kept_bonds[:, 0], kept_bonds[:, 1]
    graph = csr_matrix(
        (np.concatenate([energies[col], energies[row]]),
         (np.concatenate([row, col]), np.concatenate([col, row]))),
        shape=(n, n))
    dist, pred = dijkstra(graph, directed=True, indices=start,
                          return_predecessors=True)
    if np.isinf(dist).any():
        raise RuntimeError(f"{int(np.isinf(dist).sum())} atoms cannot be "
                           f"reached without crossing the segment")

    paths = []
    for i in range(n):
        print(f"Move path: {i}", end="\r")
        nodes = [i]
        while nodes[-1] != start:
            nodes.append(pred[nodes[-1]])
        pts = [x_o] + [xy[k] for k in reversed(nodes)]
        paths.append(interpolate_path(np.asarray(pts), n_points=n_points))
    paths = h2d(np.asarray(paths))[..., :2]
    return atoms, paths, x_o, {
        "miller": miller, "segment_local": seg, "torn_bonds": bonds[crossing],
        "x_o_local": x_o,
    }
