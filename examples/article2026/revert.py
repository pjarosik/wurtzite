"""
Taking an insertion back: Eq. (30) read backwards.

Eq. (30) carries a material point from the configuration that holds N
dislocations into the one that holds N+1:

    x = \\int_{x_o}^{\\hat x} F'_{\\Sigma_{N+1}} F_{\\Sigma_N}^{-1} d\\hat l + x_o

The hat marks the configuration BEFORE the insertion, the plain symbol the one
after; the prime marks a field of the new configuration evaluated at the image
of the point the path has reached, i.e. F'_{\\Sigma_{N+1}}(\\hat x) =
F_{\\Sigma_{N+1}}(x(\\hat x)).  The chain rule it integrates is

    dx = \\frac{\\partial x}{\\partial X}\\frac{\\partial X}{\\partial \\hat x} d\\hat x
       = F_{\\Sigma_{N+1}} F_{\\Sigma_N}^{-1} d\\hat x

Read the same chain rule the other way,

    d\\hat x = \\frac{\\partial \\hat x}{\\partial X}\\frac{\\partial X}{\\partial x} dx
            = F_{\\Sigma_N} F_{\\Sigma_{N+1}}^{-1} dx

and integrate it along a path laid in the DEFORMED configuration:

    \\hat x = \\int_{x_o}^{x} F'_{\\Sigma_N} F_{\\Sigma_{N+1}}^{-1} dl + x_o   (30')

which is the equation this module integrates.  The two differ in nothing but
the roles of the two configurations:

                  | integrand, left   | integrand, right        | path lies in
    --------------+-------------------+-------------------------+--------------
    (30)  insert  | F_{\\Sigma_{N+1}}  | F_{\\Sigma_N}^{-1}       | before
    (30') revert  | F_{\\Sigma_N}      | F_{\\Sigma_{N+1}}^{-1}   | after

so the same integrator does both, with F1 and F2 exchanged and the path taken
from the other lattice.  Three things have to be kept straight:

1. The left factor is always evaluated at the image of the running point and
   the right factor at the point of the path itself.  Reverting therefore needs
   the field of the configuration we are integrating OUT of at the path, and
   the field of the configuration we are integrating INTO at the image.

2. Both integrals start at the same material point x_o = (|b|/2, 0, 0) of the
   frame of the insertion, the point Eq. (18) leaves undisplaced.  It is fixed
   by assumption, x_o = \\hat x_o, so it is the one point where the forward and
   the backward path can be joined.

3. The displacement is multivalued: it jumps by b across the cut.  The forward
   path is kept on one side of the cut as it lies in the configuration before
   the insertion; the backward path has to be kept on the same side of the SAME
   material surface, which in the deformed configuration is the cut carried
   through the insertion (`log.last_glide_planes_displaced[-1]`).  That is the
   only place where reverting needs anything the forward run did not already
   need -- and it is a choice of branch, not an approximation.

What is NOT solved here is the inverse of the equation set (31) for the
positions of the dislocations that stay: reverting gives back the lattice, and
the dislocations already present are put back at the positions they held before
the insertion, which the forward run recorded.  For a configuration where the
insertion did move them, those positions would have to be solved for by the
same Newton scheme run backwards.  In the case this module was written for --
two dislocations sharing one core -- the insertion moves nothing, because a
dislocation does not displace itself and a coincident pair is one dislocation,
so the recorded positions ARE the solution and the revert is exact.
"""
import dataclasses

import numpy as np

from gpu_compatibility import xp, d2h, h2d
from utils import MillerIndices
import dislocations as dsl


def _local(miller, state):
    """A global DislocationsState expressed in the frame of the insertion."""
    return dsl.DislocationsState(
        ds=[miller.preprocess_dislocation(d) for d in state.ds],
        ds_rt=state.ds_rt,
    )


def revert_u(crystal_after, log, d_n, n_points=1000, max_atoms=None):
    """
    The displacement that takes the atoms of `crystal_after` back to the
    configuration they occupied before `d_n` was inserted, by integrating (30')
    atom by atom.

    :param crystal_after: the lattice AFTER the insertion (the one `displace`
      produced), with its bonds updated -- the backward paths run through its
      bond graph.
    :param log: the log `displace` returned for that insertion.  Only three
      things are taken from it: the state before the insertion (d_states[0]),
      the state after it (d_states[-1]) and the cut carried into the deformed
      configuration (last_glide_planes_displaced[-1]).
    :param d_n: the dislocation that was inserted, as it was passed to
      `displace` -- it fixes the frame of the insertion, and with it x_o.
    :return: (u, aux) with u the displacement in the GLOBAL frame, one row per
      atom of `crystal_after`.
    """
    # The frame of the insertion, rebuilt exactly as `displace` built it: it
    # depends on d_n and on the cell only, so it is the same frame the forward
    # integral was taken in, and the recorded fields can be carried into it.
    frame_b = getattr(d_n, "glide_plane_b", None)
    miller = MillerIndices(crystal=crystal_after, dislocation=d_n,
                           frame_vector=frame_b)

    state_before = _local(miller, log.d_states[0])
    state_after = _local(miller, log.d_states[-1])
    n_total = len(state_after.ds)
    # The dislocation being taken out is the last one of the state.
    new_one = {n_total - 1}

    atoms_local = miller.preprocess(h2d(crystal_after.coordinates))
    if max_atoms is not None:
        atoms_local = atoms_local[:max_atoms]
    glide_plane_local = miller.preprocess(
        h2d(log.last_glide_planes_displaced[-1]))

    be, bz = dsl.get_be_bz_of(crystal_after, state_before.ds[-1])
    x_o = h2d([0.5 * float(be), 0.0, 0.0])

    # The paths lie in the DEFORMED lattice, so the graph they run through and
    # the energies that weight it are those of the deformed configuration, and
    # the curve they must not cross is the cut carried into it.
    energies = h2d(dsl.calculate_energies(
        l=crystal_after, d_state=state_after,
        local_coordinates=atoms_local))

    paths = []
    for i, x in enumerate(atoms_local):
        print(f"Backward path: {i}", end="\r")
        paths.append(dsl.get_integration_path_via_energy(
            x_o=x_o, x_dash=x, d_state=state_after, n_points=n_points,
            energies=energies, glide_plane=glide_plane_local,
            lattice=crystal_after, atom_local_coordinates=atoms_local,
        ))
    paths = h2d(paths)[..., :2]

    # (30'): F_{\Sigma_N} at the image, F_{\Sigma_{N+1}}^{-1} at the path.
    F1 = lambda y: dsl.get_F(points=y, crystal=crystal_after,
                             d_state=state_before, exclude_beta=new_one)
    F2 = lambda p: dsl.get_F_inv(points=p, crystal=crystal_after,
                                 d_state=state_after, exclude_beta=set())

    result = dsl.integrate_paths_euler_parallel(
        x0=x_o[:2], path_points=paths, F1=F1, F2=F2)
    result = result[:, -1, :]

    u_local = xp.zeros(atoms_local.shape)
    u_local[:, :2] = result - atoms_local[:, :2]
    return d2h(miller.postprocess(u_local)), {"paths": paths, "miller": miller}


def revert(crystal_after, log, d_n, n_points=1000, bond_tolerance=0.0,
           max_atoms=None):
    """
    `crystal_after` with the insertion of `d_n` taken back, and the state of
    the dislocations that stay, as they were before it.

    :return: (lattice, dislocations, u) -- the reverted lattice, the list of
      the dislocations left in it (global frame, at their pre-insertion
      positions) and the displacement that was applied.
    """
    import wurtzite as wzt

    u = revert_u(crystal_after, log, d_n, n_points=n_points,
                 max_atoms=max_atoms)[0]
    lattice = wzt.generate.update_bonds(crystal_after.translate(u),
                                        tolerance=bond_tolerance)
    kept = list(log.d_states[0].ds[:-1])
    return lattice, kept, u
