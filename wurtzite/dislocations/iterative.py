import os
from wurtzite.dislocations.gpu import xp, d2h, h2d
import numpy as np
from typing import List, Optional, Set

import wurtzite as wzt
import matplotlib.pyplot as plt
import scipy.integrate
import dataclasses
from wurtzite.dislocations.paths import astar, interpolate_path
import copy
from scipy.integrate import quad_vec
import sys
from wurtzite.dislocations.frames import get_be_bz, broadcast_eye, get_line, line_integral, \
    MillerIndices

from wurtzite.dislocations.constants import *

# numpy < 2.0 has trapz only.
_trapezoid = getattr(xp, "trapezoid", None) or xp.trapz
import heapq
import time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class DisplacementLog:
    """
    Contains the history of all displacements performed by the `displace_all`
    function.

    :param integration_paths: integration paths used to calcuate the displacement
    """

    def __init__(self):
        self.d_states = []
        self.u_atoms = []
        self.glide_planes = []
        # The glide planes carried into the configuration AFTER the currently
        # inserted dislocation is applied. Display only -- see
        # displace_glide_plane().
        self.glide_planes_displaced = []
        self.points = []
        self.integration_paths = []
        # The integration paths of Eq. (29) that end in the reference position
        # \hat{x}_d of a dislocation ALREADY present in the lattice, i.e. the
        # ones whose line integral gives that dislocation its new position --
        # one per previously inserted dislocation, from the last iteration.
        # Display only.
        self.dislocation_paths = []
        self.energies = []
        # Convergence history of the iterative scheme solving Eq. (29):
        # a list of (max ||Psi_d||, max ||Delta x_d||) pairs [A], one per
        # iteration.
        self.convergence = []

    def log(self, d_state, u_atoms, glide_planes, points=None, integration_paths=None, energy=None,
            glide_planes_displaced=None, dislocation_paths=None):
        self.d_states.append(d_state)
        self.u_atoms.append(u_atoms)
        self.glide_planes.append(glide_planes)
        self.glide_planes_displaced.append(
            glide_planes if glide_planes_displaced is None else glide_planes_displaced)
        self.points.append(points)
        self.integration_paths.append(integration_paths)
        self.dislocation_paths.append(dislocation_paths)
        self.energies.append(energy)

    def get_u_atoms(self):
        return xp.stack(self.u_atoms)

    @property
    def last_d_state(self):
        return self.d_states[-1]

    @property
    def last_u_atoms(self):
        return self.u_atoms[-1]

    @property
    def last_glide_planes(self):
        return self.glide_planes[-1]

    @property
    def last_glide_planes_displaced(self):
        return self.glide_planes_displaced[-1]

    @property
    def last_integration_paths(self):
        return self.integration_paths[-1]

    @property
    def last_dislocation_paths(self):
        return self.dislocation_paths[-1]

    @property
    def last_energy(self):
        return self.energies[-1]


def postprocess_dislocations(d_state, miller):
    new_ds = []
    for i, d in enumerate(d_state.ds):
        current_pos = h2d(d.position).reshape(1, -1)
        new_pos = miller.postprocess_points(current_pos).squeeze()

        b = d.b
        b = d2h(b)
        d = _set_d(d, b=b)
        d = _set_d(d, position=d2h(new_pos))
        new_ds.append(d)
    return DislocationsState(ds=new_ds, ds_rt=d_state.ds_rt)


def _same_core_groups(ds, tolerance):
    """
    Which dislocations sit on one core, as one set of indices per dislocation
    (always containing the dislocation itself).

    Two dislocations sharing a core are one dislocation carrying the sum of
    their Burgers vectors: their elemental fields superpose to the field of
    that sum (CoincidentDislocations.mac -- beta is linear in b), the circuit
    around the shared core returns the sum, and the pair moves as one. Neither
    of them may therefore be pushed forward by the field of the other, Eq.
    (22), nor integrated through it, Eq. (29): that field is singular at the
    very point where it would have to be evaluated. It is the same exclusion
    that keeps a dislocation from feeling its own field, applied to the
    dislocation it is part of.

    Left to itself the algorithm does not survive the omission. Measured on
    2_dislocations_merge.py, with a second dislocation inserted onto the core
    of the first: Eq. (29) does not converge (the residual wanders between 0.1
    and 1.3 A over 20 iterations instead of falling below 1e-3), F_SigmaN(x_d)
    does not settle (changes of up to 7 after 50 passes, the elemental field
    reaching |beta| ~ 1.8 at the 0.28 A the cores end up apart), and what comes
    out encircles 5.21 A at 158 deg where the sum of the two Burgers vectors is
    3.18 A at 180 deg, with a 4-ring where the core should be.

    :param tolerance: how close two cores have to be [A] to count as one. It is
      a guard against floating-point noise in a configuration that is MEANT to
      have coincident cores, not a physical distance; 0.0 asks for equality,
      and a negative value asks for no grouping at all, i.e. for the behaviour
      the code had before this rule, which is how the paragraph above was
      measured.
    """
    pos = [np.asarray(d2h(d.position), dtype=float)[:2] for d in ds]
    return [{i} | {j for j, q in enumerate(pos)
                   if float(np.linalg.norm(p - q)) <= tolerance}
            for i, p in enumerate(pos)]


def displace(crystal, dislocations, d_n, n_iters=3, alpha=1.0, skip_np1=False, n_points=30000,
             glide_plane_margin=35, points=(), debug=False, only_inv=False, skip_ds=False, skip_atoms=False,
             same_excluded=False, only_noninv=False, plot_local_planes=False, plot_local=False, custom_paths=dict(),
             method="picard", tol=None, n_f_sigma_passes=50,
             f_sigma_tol=1e-12, coincident_tolerance=0.0):
    """
    Displaces the given crystal lattice according to the displacements
    caused by the dislocation d.

    :param dislocations: a list of dislocations already inserted in the crystal
    :param d_n: dislocation that we are inserting
    :param method: the method used to solve the nonlinear equation set (29)
      for the positions of the already inserted dislocations:
      "picard" -- successive substitution, x^{i+1} = int(...) (the historical
      behaviour of this function),
      "newton" -- the (modified) Newton-Raphson scheme, Eqs. (30)-(33):
      x^{i+1} = x^i - alpha * J^{-1} Psi^i.
    :param tol: convergence criterion [A]: the iterations are stopped as soon as
      max_d ||Delta x_d|| < tol. `None` means: always perform `n_iters`
      iterations.
    :param n_f_sigma_passes: maximum number of passes used to bring the
      F_SigmaN(x_d) of Eqs. (22) and (24) to their common fixed point at every
      iteration of Eq. (29); see the loop below. 1 recovers the single pass the
      code did before. Ignored for method="picard".
    :param f_sigma_tol: the passes above are stopped as soon as no component of
      any F_SigmaN(x_d) moves by more than this.
    :param coincident_tolerance: how close two cores have to be [A] before the
      dislocations are taken to sit on ONE core, and each of them is left out
      of what the other feels, exactly as every dislocation is already left out
      of what it feels itself (see `_same_core_groups`). 0.0, the default,
      leaves the behaviour of a configuration of distinct cores untouched.
    """

    # Move all entities into the coordinate system centered in the dislocation d.
    #
    # The frame is laid along the Burgers vector of d_n, unless d_n asks to be
    # cut along the glide plane of another direction (DislocationDef
    # .glide_plane_b): the cut is traced along the -OX axis of this frame, so
    # the frame is what decides which plane the lattice is torn along, while
    # the elemental field follows `b` whatever the frame is -- beta_sigma()
    # rotates every dislocation by calculate_rotation_matrix_for_vector(d.b).
    frame_b = getattr(d_n, "glide_plane_b", None)
    miller = MillerIndices(crystal=crystal, dislocation=d_n,
                           frame_vector=frame_b)
    # (n atoms, 3)
    # - The introduced dislocation (move to the (0, 0, 0))
    # Every dislocation passes through here once, as the one being inserted, and
    # that is the only moment its `b` is still the Miller triple it was defined
    # with -- below it becomes its direction in the frame of the insertion,
    # which is [1, 0, 0] unless the frame was laid along another direction. So
    # this is where (b_e, b_z) is read off and attached to it, to be carried
    # along from then on (cf. DislocationDef.be_bz).
    dn_be_bz = getattr(d_n, "be_bz", None)
    if dn_be_bz is None:
        be_n, bz_n = get_be_bz(crystal.cell, d_n.b)
        dn_be_bz = (float(be_n), float(bz_n))
    if frame_b is None:
        b_local = xp.asarray([1.0, 0.0, 0.0])
    else:
        b_local = h2d(crystal.cell.to_cartesian_indices(d2h(d_n.b)))
        b_local = miller.preprocess_vector(b_local)
        b_local = b_local / xp.linalg.norm(b_local)
    half_plane_local = h2d([-b_local[1], b_local[0], 0.0])
    initial_dn_local = dataclasses.replace(
        d_n, position=[0.0, 0, 0], b=d2h(b_local).tolist(),
        half_plane=d2h(half_plane_local).tolist(),
        b_ref=d2h(b_local).tolist(), be_bz=dn_be_bz,
        be_bz_ref=getattr(d_n, "be_bz_ref", None) or dn_be_bz)
    # - Other dislocations
    initial_ds_local = [miller.preprocess_dislocation(d) for d in dislocations]
    # - Atoms
    initial_atoms_local = miller.preprocess(h2d(crystal.coordinates))
    all_dislocations_local = initial_ds_local + [initial_dn_local]

    # Dislocations sharing one core are ONE dislocation, whose Burgers vector
    # is the sum of theirs, so none of them may be pushed forward by the field
    # of another, or integrated through it: at a shared core that field is the
    # singular field of the dislocation they together are. The groups are
    # fixed here, from the positions the insertion starts at, because they say
    # which dislocations the configuration is built of and not where they
    # happen to be at some iteration.
    same_core = _same_core_groups(all_dislocations_local, coincident_tolerance)

    points_local = None
    if points:
        points_local = [miller.preprocess(h2d(p)) for p in points]

    # All entities in the d_state is assumed to be located in the coordinate
    # system centered in d_n.
    d_state = DislocationsState(
        ds=all_dislocations_local,
        ds_rt=[xp.eye(2) for _ in range(len(all_dislocations_local))]
    )

    log = DisplacementLog()

    glide_planes = []
    for i in range(len(d_state.ds)):
        glide_plane = find_glide_plane(
            crystal, d_state, margin=glide_plane_margin, dislocation_nr=i,
            atoms_local=initial_atoms_local, exclude_beta=same_core[i])
        glide_planes.append(glide_plane)

    # Initialize with u = 0.
    log.log(d_state=d_state, u_atoms=xp.zeros(shape=initial_atoms_local.shape),
            glide_planes=glide_planes, points=points_local)

    initial_d_state = d_state

    # Convergence history of the iterative scheme solving Eq. (29).
    # One entry per iteration: (max ||Psi_d||, max ||Delta x_d||) [A].
    convergence = []
    # The integration paths that end in the reference positions of the
    # dislocations already present, kept from the LAST iteration. Display only.
    dislocation_paths = None

    def _settle_f_sigma(d_state):
        """
        Brings the F_SigmaN(x_d) of Eq. (22) to their fixed point, at the given
        (FIXED) positions, and returns the state with the Burgers vectors, the
        half-planes and the F's rotated accordingly.

        One pass over the dislocations is not enough. Eq. (22) carries the
        elemental field of a dislocation forward by F = F_SigmaN(x_d), the
        distortion the OTHER dislocations impose at its core, while Eq. (24)
        builds that distortion out of the very elemental fields that carry an F
        each: the F's of a configuration are a coupled fixed point. They
        contract by about a decade per pass, so a single pass leaves ~1.2e-2 in
        the components of F and ~8e-3 A in the Burgers vector of the three
        dislocation state (measured after the insertion of d_3). A pass costs
        one beta_sigma at one point per dislocation -- next to nothing against
        the line integrals of Eq. (29) -- so it is repeated until F stops
        moving.

        For method="picard" the Burgers vector is rotated from its CURRENT
        value ("obrot tylko raz"), so repeating the pass would accumulate the
        rotations; there the single pass is kept.
        """
        n_passes = 1 if method == "picard" else max(int(n_f_sigma_passes), 1)
        f_deltas = []
        for _ in range(n_passes):
            new_ds = []
            new_d_rts = []
            for j, d in enumerate(d_state.ds):
                if method == "picard":
                    # obrot tylko raz
                    rotated = d
                else:
                    # The Burgers vector is always rotated starting from its
                    # REFERENCE orientation, so that the rotations do not
                    # accumulate over the subsequent iterations.
                    rotated = _set_d(initial_d_state.ds[j], position=d.position)
                new_d = rotate_dislocation(
                    crystal=crystal, d_state=d_state,
                    rotated_dislocation=rotated,
                    exclude_beta=same_core[j]
                )
                new_ds.append(new_d)
                # IGNORE
                new_d_rts.append(xp.eye(2))

            # How far the F's moved in this pass. On the very first pass of the
            # very first iteration the dislocations carry no F yet (None, i.e.
            # the identity), so there is nothing to compare against.
            f_deltas = [
                float(xp.abs(xp.asarray(new.F_sigma)[:2, :2]
                             - xp.asarray(old.F_sigma)[:2, :2]).max())
                for new, old in zip(new_ds, d_state.ds)
                if old.F_sigma is not None and new.F_sigma is not None
            ]
            d_state = DislocationsState(ds=new_ds, ds_rt=new_d_rts)
            if f_deltas and max(f_deltas) < f_sigma_tol:
                break
        else:
            if n_passes > 1 and f_deltas:
                print(f"WARNING: F_SigmaN did not settle in {n_passes} "
                      f"passes, last change {max(f_deltas):.3e}")
        return d_state, new_d_rts

    for i in range(n_iters):
        if len(d_state.ds) > 1 and not skip_ds:
            # More than one dislocation -- we need to update the rotation
            # and location of each previous dislocation.

            # Rotate dislocations (including the currently added one).
            #
            # Eq. (22) carries the elemental field of a dislocation forward by
            # F = F_SigmaN(x_d), the distortion the OTHER dislocations impose at
            # its core, and Eq. (24) builds that distortion out of the very
            # elemental fields that carry an F each. The F's of a configuration
            # are therefore a coupled fixed point, and ONE pass over the
            # dislocations does not reach it: measured on the state obtained
            # after the insertion of d_3, a single pass per iteration leaves
            # ~1.2e-2 in the components of F and ~8e-3 A in the Burgers vector,
            # because Eq. (29) is iterated on the POSITIONS and stops on
            # max||Delta x|| < tol, which is met after 3-4 iterations while the
            # F's need ~10 passes to settle (they contract by about a decade
            # per pass).
            #
            # A pass costs one beta_sigma at one point per dislocation -- next
            # to nothing against the line integrals of Eq. (29) -- so it is
            # simply repeated here, at FIXED positions, until F stops moving.
            # For method="picard" the Burgers vector is rotated from its
            # CURRENT value ("obrot tylko raz"), so repeating the pass would
            # accumulate the rotations; there the single pass is kept.
            d_state, new_d_rts = _settle_f_sigma(d_state)

            # Number of dislocations already present in the lattice -- their
            # positions are the unknowns of the equation set (29). The position
            # of the inserted dislocation (the last one) is fixed.
            n_prev = len(initial_d_state.ds) - 1

            # Residuals Psi_d, Eq. (32), and the derivatives d Psi_d/d x_n,
            # Eq. (33), evaluated at the current iterate.
            psis = []
            jacs = []
            integrals = []
            dislocation_paths = []
            for j in range(n_prev):
                # The integration path always ends in the reference position
                # \hat{x}_d of the dislocation.
                reference_p = h2d(initial_d_state.ds[j].position)
                jacobian_dislocations = None
                if method == "newton":
                    jacobian_dislocations = set(range(n_prev)) - same_core[j]
                current_u, aux_d = get_u_new(  # (3, )
                    crystal=crystal,
                    x=reference_p.reshape(1, -1),
                    initial_d_state=initial_d_state,
                    current_d_state=d_state,
                    d_n=initial_d_state.ds[-1],
                    # Exclude beta for the displaced dislocation, and for
                    # any dislocation sharing its core -- together they are one
                    # dislocation, which does not move itself.
                    exclude_beta=same_core[j],
                    skip_np1=False,
                    n_points=n_points,
                    jacobian_dislocations=jacobian_dislocations,
                )
                # The value of the line integral of Eq. (29).
                integral = reference_p + current_u.squeeze()
                integrals.append(integral)
                # (1, n points, 3) -> (n points, 3); display only.
                dislocation_paths.append(aux_d["integration_paths"][0])
                psis.append(integral - h2d(d_state.ds[j].position))
                jacs.append(aux_d["jacobian"])

            if method == "picard":
                # x^{i+1} = int(...), i.e. the integral is taken as the new
                # position, and the correction is measured with respect to the
                # reference position of the dislocation.
                deltas = [integrals[j] - h2d(initial_d_state.ds[j].position)
                          for j in range(n_prev)]
            elif method == "newton":
                deltas = newton_raphson_step(psis=psis, jacs=jacs, alpha=alpha)
            else:
                raise ValueError(f"Unknown method: {method}")

            residual = max(float(xp.linalg.norm(h2d(p)[:2])) for p in psis)
            step = max(float(xp.linalg.norm(h2d(dx)[:2])) for dx in deltas)
            convergence.append((residual, step))
            print(f"Iteration {i}: max||Psi|| = {residual:.3e} A, "
                  f"max||dx|| = {step:.3e} A")

            new_ds = []
            for j in range(n_prev):
                if method == "picard":
                    # NOTE: historically the Burgers vector determined in the
                    # rotation step above was dropped for the previous
                    # dislocations, and the correction was always referred to
                    # the reference position.
                    d = initial_d_state.ds[j]
                else:
                    d = d_state.ds[j]
                new_p = h2d(d.position) + deltas[j]
                new_ds.append(_set_d(d, position=new_p))

            # Leave the d_n unmodified.
            new_ds.append(d_state.ds[-1])
            d_state = DislocationsState(ds=new_ds, ds_rt=new_d_rts)

            if tol is not None and step < tol:
                print(f"Converged after {i+1} iteration(s) "
                      f"(max||dx|| = {step:.3e} A < {tol:.3e} A).")
                break

    # The last thing the loop above did was move the dislocations, and nothing
    # has rotated them since: the state would be returned with the Burgers
    # vectors and the F's of Eq. (22) belonging to the positions held BEFORE
    # that last correction. The correction is below `tol`, but F reacts to it
    # some forty times over (~1.2e-2 in the components of F for the 3e-4 A last
    # step of the insertion of d_3), so the F's are settled once more here, at
    # the final positions.
    if len(d_state.ds) > 1 and not skip_ds:
        d_state, _ = _settle_f_sigma(d_state)

    current_d_state = d_state

    # Find glide planes.
    #
    # Two sets, because the curve has two jobs that pull apart once
    # USE_LATTICE_BURGERS_CORRECTION turns `b` into the direction of
    # M^-1 b_lattice. `glide_planes` is the one Eq. (29) gives, the image of
    # the reference plane X^2 = const; it is what get_integration_path_via_energy
    # splits the lattice graph along, and it must not change or the atoms move.
    # `glide_planes_draw` is the one the figures show, traced tangent to `b` at
    # the core so that it agrees with the tee, which is drawn from `b`. With
    # the correction off the two are the same curve term for term.
    glide_planes = []
    for i in range(len(d_state.ds)):
        glide_plane = find_glide_plane(
            crystal, initial_d_state, margin=glide_plane_margin, dislocation_nr=i, debug=True,
            atoms_local=initial_atoms_local, exclude_beta=same_core[i])
        glide_planes.append(glide_plane)
    draw_normal_from_b = (TRACE_GLIDE_PLANE_ALONG_B
                          and USE_LATTICE_BURGERS_CORRECTION)
    if draw_normal_from_b:
        glide_planes_draw = [
            find_glide_plane(
                crystal, initial_d_state, margin=glide_plane_margin,
                dislocation_nr=i, atoms_local=initial_atoms_local,
                normal_from_b=True, exclude_beta=same_core[i])
            for i in range(len(d_state.ds))
        ]
    else:
        glide_planes_draw = glide_planes

    if plot_local:
        # DEBUG PLOTTING

        import matplotlib.pyplot as plt
        import wurtzite as wzt
        local_crystal = dataclasses.replace(
            crystal,
            coordinates=d2h(initial_atoms_local)
        )
        # Plotting beta.
        npoints = 1000
        x = np.linspace(-40, 30, npoints)
        y = np.linspace(-40, 40, npoints)
        X, Y = np.meshgrid(x, y)

        pp = np.column_stack([X.ravel(), Y.ravel()])
        pp = h2d(pp)
        _, bb = beta_sigma(points=pp, crystal=crystal, d_state=initial_d_state, return_beta=0)

        checkpoints = [(0, 0), (0, 1), (1, 0), (1, 1)]
        titles = [r"$\beta_{1, " + f"{c0+1}{c1+1}" + "}$" for c0, c1 in checkpoints]

        fig, axes = plt.subplots(2, 2, constrained_layout=True)

        for checkpoint, title in zip(checkpoints, titles):
            ax = axes[checkpoint[0], checkpoint[1]]
            wzt.visualization.plot_atoms_2d(
                local_crystal, xlim=(-45, 45), ylim=(-15, 25), fig=fig, ax=ax
            )
            ax.set_title(title)
            bbb = bb[:, checkpoint[0], checkpoint[1]]
            bbb = bbb.reshape(X.shape)
            cs = ax.contourf(
                X, Y, d2h(xp.log10(np.abs(bbb)+1e-9)), levels=50,
                cmap="jet",
                zorder=-1000
            )
            fig.colorbar(cs, ax=ax, orientation="vertical")
            for d in initial_d_state.ds:
                if isinstance(d.position, xp.ndarray):
                    d = dataclasses.replace(d, position=d2h(d.position))
                if isinstance(d.b, xp.ndarray):
                    d = dataclasses.replace(d, b=d2h(d.b))
                wzt.visualization.display_tee_2d(ax, d, scale=0.5)

            def make_format():
                def format_coord(x_mouse, y_mouse):
                    col = np.searchsorted(x, x_mouse) - 1
                    row = np.searchsorted(y, y_mouse) - 1
                    if 0 <= col < len(x) and 0 <= row < len(y):
                        z = bbb[row, col]
                        return f"x={x_mouse:.2f}, y={y_mouse:.2f}, z={z:.3f}"
                    else:
                        return f"x={x_mouse:.2f}, y={y_mouse:.2f}"
                return format_coord

            ax.format_coord = make_format()
        plt.show()

    if plot_local_planes:
        # DEBUG PLOTTING
        import matplotlib.pyplot as plt
        import wurtzite as wzt
        local_crystal = dataclasses.replace(
            crystal,
            coordinates=d2h(initial_atoms_local)
        )
        fig, ax = plt.subplots(1, 1, constrained_layout=True)

        wzt.visualization.plot_atoms_2d(
                local_crystal, xlim=(-45, 45), ylim=(-15, 25), fig=fig, ax=ax
            )
        for d in initial_d_state.ds:
            if isinstance(d.position, xp.ndarray):
                d = dataclasses.replace(d, position=d2h(d.position))
            if isinstance(d.b, xp.ndarray):
                d = dataclasses.replace(d, b=d2h(d.b))
            wzt.visualization.display_tee_2d(ax, d, scale=0.5)

        ax.plot(glide_planes[-1][:, 0], glide_planes[-1][:, 1])
        plt.show()



    # Update atom locations.
    initial_p = h2d(initial_atoms_local)  # (n atoms, 3)

    u_atoms = xp.zeros(crystal.coordinates.shape)
    aux = {"integration_paths": None, "energies": None}

    if not skip_atoms:
        u_atoms, aux = get_u_new(  # (n atoms, 3)
            crystal=crystal,
            x=initial_p,
            initial_d_state=initial_d_state,
            current_d_state=current_d_state,
            d_n=initial_d_state.ds[-1],
            skip_np1=skip_np1,
            n_points=n_points,
            debug=debug,
            only_inv=only_inv,
            glide_planes=glide_planes,
            same_excluded=same_excluded,
            only_noninv=only_noninv,
            path_via_energy=True,
            atom_local_coordinates=initial_p,
            custom_paths=custom_paths
        )
    u_atoms = xp.stack(u_atoms)

    output_points = []
    if points:
        for pp in points_local:
            u_points, _ = get_u_new(  # (n atoms, 3)
                crystal=crystal,
                x=pp,
                initial_d_state=initial_d_state,
                current_d_state=current_d_state,
                d_n=initial_d_state.ds[-1],
                skip_np1=skip_np1,
                n_points=n_points,
                same_excluded=same_excluded,
                only_noninv=only_noninv,
            )
            pp = pp + u_points
            output_points.append(pp)

    # Presentation only: the same glide planes, carried into the configuration
    # obtained after the current dislocation is inserted (that is the
    # configuration in which the atoms are drawn).
    if skip_atoms:
        glide_planes_displaced = glide_planes_draw
    else:
        glide_planes_displaced = [
            displace_glide_plane(g, atoms_local=initial_p, u_atoms=u_atoms)
            for g in glide_planes_draw
        ]

    log.log(d_state=current_d_state, u_atoms=u_atoms,
        glide_planes=glide_planes_draw,
        points=output_points,
        integration_paths=aux["integration_paths"],
        energy=aux["energies"],
        glide_planes_displaced=glide_planes_displaced,
        dislocation_paths=dislocation_paths,
    )

    # Move back all the dislocations and atoms to the global coordinate system.
    # postprocess
    postprocessed_log = DisplacementLog()
    for u, d, gs, gds, p, ip, dp in zip(log.u_atoms, log.d_states,
                                        log.glide_planes,
                                        log.glide_planes_displaced, log.points,
                                        log.integration_paths,
                                        log.dislocation_paths):
        u = d2h(miller.postprocess(u))
        new_gs = []
        for g in gs:
            g = d2h(miller.postprocess_points(g))
            new_gs.append(g)
        new_gds = []
        for g in gds:
            g = d2h(miller.postprocess_points(g))
            new_gds.append(g)

        new_points = []
        if points:
            for pp in p:
                if pp is not None:
                    pp = d2h(miller.postprocess_points(pp))
                    new_points.append(pp)

        # The paths ending in the reference position of a dislocation, one
        # (n points, 3) polyline per previously inserted dislocation.
        new_dp = None
        if dp is not None:
            new_dp = [d2h(miller.postprocess_points(q)) for q in dp]

        new_ip = []

        if ip is not None:
            # ip: (n atoms, n points, 3)
            actual_shape = ip.shape
            ip = ip.reshape(-1, 3)  # (n total points, 3)
            ip = d2h(miller.postprocess_points(ip))
            ip = ip.reshape(actual_shape)  # (n atoms, n points, 3)
            new_ip.append(ip)

        new_ds = []
        for dislocation in d.ds:
            dislocation = miller.postprocess_dislocation(dislocation)
            new_ds.append(dislocation)
        d = dataclasses.replace(d, ds=new_ds)
        postprocessed_log.log(
            d_state=d,
            u_atoms=u,
            glide_planes=new_gs,
            points=new_points,
            integration_paths=new_ip,
            glide_planes_displaced=new_gds,
            dislocation_paths=new_dp,
        )
    postprocessed_log.convergence = convergence

    return postprocessed_log


def get_u_new(x, initial_d_state, crystal, d_n, skip_np1, current_d_state,
              exclude_beta: set = None, n_points=20000, debug=False, only_inv=False,
              glide_planes=None, same_excluded=False, only_noninv=False,
              path_via_energy=False, atom_local_coordinates=None, custom_paths=dict(),
              jacobian_dislocations=None):
    """
    :param x_0: the initial position of the atom (before iterating)
    :param jacobian_dislocations: a collection of dislocation numbers for which
      the derivative of the computed line integral with respect to the
      dislocation position should be determined (Eq. (33)); the derivatives are
      returned in aux["jacobian"] as a dictionary
      dislocation number -> (n x, 2, 2) array

    NOTE: the crystal.coordinates are in the GLOBAL coordinate system; please
    atom_local_coordinates instead.
    """

    be, bz = get_be_bz_of(crystal, d_n)
    x_o = h2d([0.5 * float(be), 0.0, 0.0])
    x_dash = x

    if exclude_beta is None:
        exclude_beta = set()

    n_x = x.shape[0]

    paths = []
    energies = h2d([])
    if path_via_energy:
        energies = calculate_energies(l=crystal, d_state=initial_d_state,
                                      local_coordinates=atom_local_coordinates)
    energies = h2d(energies)

    for i, x_d in enumerate(x_dash):
        # UWAGA: tutaj jest licze wg konfiguracji pierwotnej, gdyz sciezke
        #  calkowania tez mamy wg konfiguracji pierwotnej (int_{x_o}^{\dash{x}}

        print(f"Integration path: {i}", end="\r")
        custom_path_fn = custom_paths.get(i)
        if glide_planes is not None:
            glide_plane = glide_planes[-1]
        else:
            glide_plane = None
        if custom_path_fn:
            p = custom_path_fn(
                x_o=x_o, x_dash=x_d, d_state=initial_d_state, n_points=n_points,
                energies=energies, excluded_dislocations=exclude_beta,
                glide_plane=glide_plane, lattice=crystal,
                atom_local_coordinates=atom_local_coordinates
            )
        elif not path_via_energy:
            p = get_integration_path(
                x_o=x_o, x_dash=x_d, d_state=initial_d_state, n_points=n_points,
                excluded_dislocations=exclude_beta, glide_plane=glide_plane
            )
        else:
            p = get_integration_path_via_energy(
                x_o=x_o, x_dash=x_d, d_state=initial_d_state, n_points=n_points,
                energies=energies, excluded_dislocations=exclude_beta,
                glide_plane=glide_plane, lattice=crystal,
                atom_local_coordinates=atom_local_coordinates
            )
        paths.append(p)

            # TODO only for debug purposes!
        # if i == 223 and only_inv:
        #     print("APPENDING ONLY!")
        #     p = paths[221].copy()
        #     # print(p.shape)
        #     # print(x_d)
        #     p[-1, :] = x_d[:2]
        #     # p = np.concatenate((p, x_d[:2].reshape(1, 2)))
        #     # print(p.shape)
    # if only_inv:
    #     p = paths[223].copy()
    #     p[-1, :] = x_dash[221, :2]
    #     paths[221] = p

    paths = h2d(paths)  # (n atoms, n steps, 2)

    paths_orig = paths.copy()
    paths_orig = xp.pad(paths_orig, ((0, 0), (0, 0), (0, 1)))
    paths_orig[..., 2] = 0

    # Ignore 3rd dimension
    paths = paths[..., :2]  # (n atoms, n steps, 2)
    x_o = x_o[:2]  # (2, )

    # F_2_{\Sigma_N} (!)
    F_2_excluded_beta = exclude_beta.copy()
    F_2_excluded_beta.add(len(initial_d_state.ds) - 1)

    F1_exclude_beta = exclude_beta
    if same_excluded:
        F1_exclude_beta = F_2_excluded_beta

    F1 = lambda x: get_F(
        points=x,
        crystal=crystal,
        d_state=current_d_state,
        exclude_beta=F1_exclude_beta
    )

    F2 = lambda x: get_F_inv(
        points=x,
        crystal=crystal,
        d_state=initial_d_state,
        exclude_beta=F_2_excluded_beta
    )

    jacobian = None
    if jacobian_dislocations:
        dbetas = {
            n: (lambda y, n=n: dbeta_sigma_single(
                points=y, crystal=crystal, d_state=current_d_state,
                dislocation_nr=n))
            for n in jacobian_dislocations
        }
        result, jacobian = integrate_paths_euler_parallel_with_jacobian(
            x0=x_o, path_points=paths, F1=F1, F2=F2, dbetas=dbetas
        )
    else:
        if only_inv:
            func = integrate_paths_euler_parallel_only_inv
        elif only_noninv:
            func = integrate_paths_euler_parallel_only_noninv
        else:
            func = integrate_paths_euler_parallel

        result = func( # (n traj (atoms), n_steps, 2)
            x0=x_o,
            path_points=paths,
            # F_{\Sigma_{N+1}}
            F1=F1,
            # F^{-1}_{\Sigma_N}
            F2=F2
        )
    result = result[:, -1, :]  # Use the final integration value (n atoms, 2)
    # Just for the backward compatibility -- return displacement instead of the
    # final position.
    # NOTE: the line integration is performed in the plane perpendicular to the
    # dislocation lines, so the out-of-plane component of the displacement
    # vanishes (the screw component of the Burgers vector is carried by the
    # \beta_{z\cdot} components of the distortion field, not by this integral).
    u = xp.zeros(x.shape)
    u[:, :2] = result - x[:, :2]
    return u, {"integration_paths": paths_orig, "energies": energies,
               "jacobian": jacobian}


def get_F_inv(points, crystal, d_state, exclude_beta):
    beta_s = beta_sigma(
        points=points,
        crystal=crystal,
        d_state=d_state,
        exclude_beta=exclude_beta,
    )
    one = broadcast_eye(2, beta_s.shape[0])
    F_inv = (one - beta_s)
    return F_inv


def get_F(points, crystal, d_state, exclude_beta):
    F_inv = get_F_inv(points=points, crystal=crystal, d_state=d_state,
                      exclude_beta=exclude_beta).reshape((-1, 2, 2))
    det_mask = xp.isclose(xp.linalg.det(F_inv), 0)
    F_inv[det_mask, ...] = xp.eye(2)
    F = xp.linalg.inv(F_inv)
    # TODO: should be zero or one?
    F[det_mask, ...] = xp.eye(2)
    return F


def integrate_paths_euler_parallel_only_inv(x0, path_points, F1, F2):
    """
    Euler integration for many independent paths in parallel on GPU (CuPy).

    Parameters
    ----------
    x0 : xp.ndarray, shape (2,)
        Common initial position for all trajectories.
    path_points : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Path points for each trajectory.
    F1 : callable
        F1(y) -> (n_traj, 2, 2). Vectorized over batch of y.
    F2 : callable
        F2(p) -> (n_traj, 2, 2). Vectorized over batch of p.

    Returns
    -------
    traj : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Trajectories of all initial points along their own path.
    """
    dl_list = xp.diff(path_points, axis=1)  # (n_traj (atoms), n_steps, 2)
    n_traj, n_steps = dl_list.shape[0], dl_list.shape[1]

    traj = xp.zeros((n_traj, n_steps + 1, 2), dtype=xp.float64)
    traj[:, 0, :] = x0  # same initial point for all trajectories

    y = xp.broadcast_to(x0, (n_traj, 2)).copy()  # current states for each trajectory
    p = path_points[:, 0, :].copy()

    for i in range(n_steps):
        print(f"Step: {i}", end="\r")
        # F1(y_i) and F2(p_i) for all trajectories in batch
        # TODO F1y = F1(y)          # (n_traj, 2, 2)
        F2p = F2(p)          # (n_traj, 2, 2)
        # TODO mat = xp.matmul(F1y, F2p)  # (n_traj, 2, 2)
        mat = F2p
        dy = xp.einsum('nij,nj->ni', mat, dl_list[:, i, :])
        y = y + dy
        traj[:, i+1, :] = y
        p = p + dl_list[:, i, :]   # update path position per trajectory

    return traj


def integrate_paths_euler_parallel_only_noninv(x0, path_points, F1, F2):
    """
    ONLY NON INV.
    Euler integration for many independent paths in parallel on GPU (CuPy).

    Parameters
    ----------
    x0 : xp.ndarray, shape (2,)
        Common initial position for all trajectories.
    path_points : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Path points for each trajectory.
    F1 : callable
        F1(y) -> (n_traj, 2, 2). Vectorized over batch of y.
    F2 : callable
        F2(p) -> (n_traj, 2, 2). Vectorized over batch of p.

    Returns
    -------
    traj : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Trajectories of all initial points along their own path.
    """
    dl_list = xp.diff(path_points, axis=1)  # (n_traj (atoms), n_steps, 2)
    n_traj, n_steps = dl_list.shape[0], dl_list.shape[1]

    traj = xp.zeros((n_traj, n_steps + 1, 2), dtype=xp.float64)
    traj[:, 0, :] = x0  # same initial point for all trajectories

    y = xp.broadcast_to(x0, (n_traj, 2)).copy()  # current states for each trajectory
    p = path_points[:, 0, :].copy()

    for i in range(n_steps):
        print(f"Step: {i}", end="\r")
        # F1(y_i) and F2(p_i) for all trajectories in batch
        F1y = F1(y)          # (n_traj, 2, 2)
        # F2p = F2(p)          # (n_traj, 2, 2)
        # mat = xp.matmul(F1y, F2p)  # (n_traj, 2, 2)
        mat = F1y

        dy = xp.einsum('nij,nj->ni', mat, dl_list[:, i, :])
        y = y + dy
        traj[:, i+1, :] = y
        p = p + dl_list[:, i, :]   # update path position per trajectory

    return traj


def integrate_paths_euler_parallel(x0, path_points, F1, F2):
    """
    Euler integration for many independent paths in parallel on GPU (CuPy).

    Parameters
    ----------
    x0 : xp.ndarray, shape (2,)
        Common initial position for all trajectories.
    path_points : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Path points for each trajectory.
    F1 : callable
        F1(y) -> (n_traj, 2, 2). Vectorized over batch of y.
    F2 : callable
        F2(p) -> (n_traj, 2, 2). Vectorized over batch of p.

    Returns
    -------
    traj : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Trajectories of all initial points along their own path.
    """
    dl_list = xp.diff(path_points, axis=1)  # (n_traj (atoms), n_steps, 2)
    n_traj, n_steps = dl_list.shape[0], dl_list.shape[1]

    traj = xp.zeros((n_traj, n_steps + 1, 2), dtype=xp.float64)
    traj[:, 0, :] = x0  # same initial point for all trajectories

    y = xp.broadcast_to(x0, (n_traj, 2)).copy()  # current states for each trajectory
    p = path_points[:, 0, :].copy()

    for i in range(n_steps):
        print(f"Step: {i}", end="\r")
        # F1(y_i) and F2(p_i) for all trajectories in batch
        F1y = F1(y)          # (n_traj, 2, 2)
        F2p = F2(p)          # (n_traj, 2, 2)
        mat = xp.matmul(F1y, F2p)  # (n_traj, 2, 2)

        dy = xp.einsum('nij,nj->ni', mat, dl_list[:, i, :])
        y = y + dy
        traj[:, i+1, :] = y
        p = p + dl_list[:, i, :]   # update path position per trajectory

    return traj


def integrate_paths_trapezoid_parallel(x0, path_points, F1, F2):
    """
    Trapezoidal integration for many independent paths in parallel on GPU (CuPy).

    Parameters
    ----------
    x0 : xp.ndarray, shape (2,)
        Common initial position for all trajectories.
    path_points : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Path points for each trajectory.
    F1 : callable
        F1(y) -> (n_traj, 2, 2). Vectorized over batch of y.
    F2 : callable
        F2(p) -> (n_traj, 2, 2). Vectorized over batch of p.

    Returns
    -------
    traj : xp.ndarray, shape (n_traj, n_steps+1, 2)
        Trajectories of all initial points along their own path.
    """
    dl_list = xp.diff(path_points, axis=1)  # (n_traj, n_steps, 2)
    n_traj, n_steps = dl_list.shape[0], dl_list.shape[1]

    traj = xp.zeros((n_traj, n_steps + 1, 2), dtype=xp.float64)
    traj[:, 0, :] = x0

    y = xp.broadcast_to(x0, (n_traj, 2)).copy()
    p = path_points[:, 0, :].copy()

    for i in range(n_steps):
        print(f"Trapezoid step: {i}", end="\r")
        dl = dl_list[:, i, :]

        # --- f(y_i, p_i) ---
        F1y = F1(y)
        F2p = F2(p)
        mat = xp.matmul(F1y, F2p)
        f_i = xp.einsum('nij,nj->ni', mat, dl)

        # provisional step y* and next path point p_{i+1}
        y_star = y + f_i
        p_next = p + dl

        # --- f(y*, p_{i+1}) ---
        F1y_star = F1(y_star)
        F2p_next = F2(p_next)
        mat_star = xp.matmul(F1y_star, F2p_next)
        f_star = xp.einsum('nij,nj->ni', mat_star, dl)

        # trapezoidal update
        dy = 0.5 * (f_i + f_star)
        y = y + dy
        traj[:, i+1, :] = y
        p = p_next

    return traj


def integrate_path_euler(x0, path_points, F1, F2):
    """
    NOTE: assuming, that x0, dl_list, F1, F2 are all 2D.
    """
    dl_list = xp.diff(path_points, axis=0)
    dl_list = h2d(dl_list)
    y = xp.zeros((len(dl_list) + 1, 2))

    y[0] = x0

    # Current position of the traversed path (we start at the position p, then we are moving along the path).
    p = x0

    for i, dl in enumerate(dl_list):
        # F1(x_i) + F2(x^_i)
        mat = F1(y[i]) @ F2(p)
        y[i+1] = y[i] + mat @ dl
        p += dl

    return y


def delta_u(crystal, point, current_u, d_state, d_n, exclude_beta=None):
    """
    Calculate delta u = - jac(psi) * psi

    :param points: the CURRENT positions of the atoms/dislocations
    :param current_us: the CURRENT displacement field of the atoms/dislocations
    :param d_n: the introduced dislocation
    """
    if exclude_beta is None:
        exclude_beta = {}
    u = get_u(
        crystal=crystal,
        point=point,
        d_n=d_n,
        d_state=d_state, exclude_beta=exclude_beta
    )
    psi = current_u - u
    psi = psi.squeeze()
    psi_jac = xp.eye(3) + integrand(
        crystal=crystal,
        points=point.reshape(1, -1),
        d_state=d_state, exclude_beta=exclude_beta)
    psi_jac = psi_jac.squeeze()
    # TODO singularity? anyway, we should see errors if the given array
    #  is not reversible
    psi_jac_inv = xp.linalg.inv(psi_jac)
    return (-1)*xp.matmul(psi_jac_inv, psi)


@dataclasses.dataclass
class DislocationsState:
    """
    Describes the current configuration of dislocations.
    """
    ds: List[wzt.model.DislocationDef]
    ds_rt: List[xp.ndarray]

    def copy(self, **kwargs):
        return DislocationsState(**{**self.__dict__, **kwargs})

    def get_current_d_n(self):
        return self.ds[-1]


def get_integration_path(
        x_o, x_dash, d_state, n_points=30000, debug=False,
        excluded_dislocations=(),
        glide_plane=None,
        lattice=None
    ):
    excluded_dislocations = set(excluded_dislocations)

    dislocation = d_state.ds[-1]
    d_y = dislocation.position[1]
    # TODO tutaj powinno byc znalezienie najblizszego punktu na linii rozciecia

    # Initially assume straight line.
    direction = xp.sign(x_dash.squeeze()[1] - h2d(dislocation.position)[1])
    # if glide_plane is not None:
    #     gp_l, gp_r = np.min(glide_plane[:, 0]), np.max(glide_plane[:, 1])
    #     xx = x_dash.squeeze()[0]
    #     if xx > gp_l and xx < gp_r:
    #         x_dist = np.abs(glide_plane[:, 0] - x_dash.squeeze()[0])
    #         assert np.min(x_dist) < 1
    #         idx = np.argmin(x_dist)
    #         y_closest = glide_plane[idx, 1]
    #         direction = xp.sign(x_dash.squeeze()[1] - y_closest)

    d_position = [d2h(h2d(d.position))
                  for i, d in enumerate(d_state.ds)
                  if i not in excluded_dislocations]
    if direction == 0:
        # The target lies exactly on the cut of the dislocation being inserted,
        # which happens e.g. when two cores coincide. The displacement is
        # two-valued there -- it jumps by b across the cut -- so the geometry
        # offers no side to read off. Integrate from the +OY side; which branch
        # of the displacement that picks is the choice of the cut itself.
        direction = xp.asarray(1.0)

    x_o = d2h(x_o)
    x_dash = d2h(x_dash)
    direction = d2h(direction)

    offset = direction * np.asarray([0.0, 2.0, 0.0])
    start = np.asarray(x_o).squeeze() + offset
    goal = x_dash

    # TODO zmienione na 2!
    DEFAULT_TOLERANCE = 2.0 - 1e-3
    DEFAULT_GLIDE_PLANE_TOLERANCE = 1e-3

    def is_restricted_by_dislocation_square(x, y, tolerance=DEFAULT_TOLERANCE, return_dislocation_nr=False):
        for d_i, d in enumerate(d_position):
            if abs(x-d[0]) <= tolerance and abs(y-d[1]) <= tolerance:
                if return_dislocation_nr:
                    return True, d_i
                else:
                    return True
        if return_dislocation_nr:
            return False, None
        else:
            return False

    def is_restricted_by_glide_plane(x, y, tolerance=DEFAULT_GLIDE_PLANE_TOLERANCE):
        if direction < 0.0:
            return y > d_y - tolerance
        else:
            return y < d_y + tolerance


    def is_restricted(x, y, tolerance_dislocation=DEFAULT_TOLERANCE, tolerance_glide_plane=DEFAULT_GLIDE_PLANE_TOLERANCE):
        return (
            is_restricted_by_dislocation_square(x, y, tolerance=tolerance_dislocation)
         or is_restricted_by_glide_plane(x, y, tolerance=tolerance_glide_plane)
        )

    inside_dis, nr = is_restricted_by_dislocation_square(x=x_dash[0], y=x_dash[1], return_dislocation_nr=True)
    if inside_dis:
        d_conflict_x, d_conflict_y, _ = d_position[nr].squeeze()
        offset = DEFAULT_TOLERANCE + 0.5
        left_point = (d_conflict_x - offset, x_dash[1])
        right_point = (d_conflict_x + offset, x_dash[1])
        up_point = (x_dash[0], d_conflict_y + offset)
        down_point = (x_dash[0], d_conflict_y - offset)
        ppp = (left_point, right_point, up_point, down_point)
        ppp = [np.asarray(p) for p in ppp if not is_restricted(p[0], p[1])]

        if not ppp:
            raise ValueError("Could not find closest point!")

        ppp_dist = [(p, np.sum(np.abs(np.asarray(p - x_dash[:2]))).item()) for p in ppp]
        goal = min(ppp_dist, key=lambda p: p[1])[0]

    points = astar(start=start, goal=goal, is_restricted=is_restricted,
                   step=DEFAULT_TOLERANCE, goal_tol=DEFAULT_TOLERANCE+1e-1)

    points.insert(0, x_o.squeeze()[:2])
    if inside_dis:
        points.append(x_dash.squeeze()[:2])


    points = interpolate_path(points, n_points=n_points)
    points = np.stack(points)
    return points


def get_u(point, d_n, crystal, d_state: DislocationsState,
          exclude_beta: set = None):
    be, bz = get_be_bz_of(crystal, d_n)
    x_o = h2d([0.5 * float(be), 0.0, 0.0])
    x_dash = point

    if exclude_beta is None:
        exclude_beta = {}

    points = get_integration_path(x_o=x_o, x_dash=x_dash, d_state=d_state)
    vals = integrand(
        points=points,
        crystal=crystal,
        d_state=d_state,
        exclude_beta=exclude_beta
    )
    return line_integral(path=points, vals=vals)


def integrand(points, crystal, d_state, exclude_beta):
    n_points, n_dims = points.shape
    beta_s, beta_i = beta_sigma(
        points=points,
        crystal=crystal,
        d_state=d_state,
        exclude_beta=exclude_beta,
        # the currently inserted dislocation -- the last one in the state
        return_beta=len(d_state.ds)-1
    )

    one = broadcast_eye(2, beta_s.shape[0])
    F_inv = (one - beta_s)

    det_mask = xp.isclose(xp.linalg.det(F_inv), 0)
    F_inv[det_mask, ...] = xp.eye(2)
    F = xp.linalg.inv(F_inv)
    # TODO: should be zero or one?
    F[det_mask, ...] = xp.eye(2)

    result = xp.zeros((n_points, n_dims, n_dims))
    result[:, :2, :2] = xp.matmul(F, beta_i)
    return result


def calculate_rotation_matrix_for_vector(v):
    """
    Calculates matrix to the local coordinate system according to the
    given burgers vector v.

    Wynikowa macierz to:

    # [v, orto_v, 0]
    # [v, orto_v, 0]
    # [v, orto_v, 1]

    gdzie:
     - v to przekazany w parametrach wektor (wektor Burgersa),
     - orto_v to wektor v obrócony o 90 stopni:

     orto_v = [[0, -1]  * v
               [1,  0]]

    """
    # TODO ignoring OZ
    v = h2d(v)[:2]
    ba = v / xp.linalg.norm(v)

    ba_orto = xp.array([[0, -1],
                        [1, 0]]).dot(ba)
    ba_z = h2d([0, 0, 1])
    # R_i =
    rotmatrix = xp.eye(2)
    rotmatrix[:2, 0] = ba
    rotmatrix[:2, 1] = ba_orto
    return rotmatrix


# Eq. (35) of the paper: the elemental lattice distortion field of a
# dislocation is not merely rotated into the perfect-lattice frame, it is also
# carried forward by the deformation the OTHER dislocations have already
# imposed at its core,
#
#     beta_d(x) = F [R_d beta(x') R_d^T] F^T / det F,   x' = R_d^T (x - x_d)
#
# with F = F_SigmaN(x_d) of Appendix D, i.e. the total distortion at the core of
# d with its own elemental field excluded. F is a constant per dislocation, not
# a field, so the push-forward costs one 2x2 congruence per elemental field.
#
# Set to False to recover beta_d(x) = R_d beta(x') R_d^T, the rotation-only form
# the code used before, for comparison.
USE_EQ35_PUSH_FORWARD = True


def _push_forward(betas, F_sigma):
    """
    The F [...] F^T / det F of Eq. (35), applied to a stack of (n, 2, 2)
    elemental distortions. `F_sigma` None (a lone dislocation) means identity.
    """
    if not USE_EQ35_PUSH_FORWARD or F_sigma is None:
        return betas
    F = xp.asarray(F_sigma)[:2, :2]
    det = xp.linalg.det(F)
    return (F.reshape(1, 2, 2) @ betas @ F.T.reshape(1, 2, 2)) / det


# Eq. (22) carries the elemental field of a dislocation by F_SigmaN(x_d), the
# distortion at its CORE -- one constant tensor per dislocation (Appendix D).
# The slip the dislocation then imposes across its cut is the same vector all
# along it, while the lattice translation the two lips would have to re-register
# by is F_SigmaN(x) b_ref, which VARIES along the cut. Measured on the
# configuration d_7 is inserted into, that translation turns by 16.3 deg between
# its core and the far end of its cut (and the core value sits at one end of the
# range), which leaves the rebonded pairs along the cut 0.2-0.7 A too far apart:
# those are the bonds that disappear from the figures.
#
# With this switch on, the push-forward uses the LOCAL F_SigmaN(x) instead:
#
#     beta_d(x) = F(x) [R beta(x') R^T] F(x)^T / det F(x),
#     F(x) = (1 - sum_{k != d} beta_k(x))^-1
#
# which is the same formula with the field in place of its value at the core.
# F(x) is built from the very fields it corrects, so it is iterated a few times
# (the same fixed point as in displace(), now at every point).
USE_LOCAL_F_PUSH_FORWARD = False
# Passes over the dislocations, and the guard against the neighbourhood of
# ANOTHER core, where 1 - sum beta is singular and F(x) blows up: a point whose
# det(F) falls outside this window keeps its elemental field unpushed.
LOCAL_F_PASSES = 3
LOCAL_F_DET_RANGE = (0.2, 5.0)


def _push_forward_local(bare):
    """
    Eq. (22) with F taken at the point. `bare` is the list of the rotated but
    NOT pushed elemental fields, each (n points, 2, 2); the pushed fields are
    returned in the same order.
    """
    if len(bare) < 2:
        return bare
    n = bare[0].shape[0]
    eye = broadcast_eye(2, n)
    cur = [b.copy() for b in bare]
    for _ in range(max(int(LOCAL_F_PASSES), 1)):
        total = sum(cur)
        new = []
        for k, b0 in enumerate(bare):
            F_inv = eye - (total - cur[k])
            det_inv = xp.linalg.det(F_inv)
            ok = ((det_inv > 1.0 / LOCAL_F_DET_RANGE[1])
                  & (det_inv < 1.0 / LOCAL_F_DET_RANGE[0]))
            F = xp.linalg.inv(xp.where(ok.reshape(-1, 1, 1), F_inv, eye))
            det = xp.linalg.det(F)
            pushed = (F @ b0 @ xp.transpose(F, (0, 2, 1))) / det.reshape(-1, 1, 1)
            new.append(xp.where(ok.reshape(-1, 1, 1), pushed, b0))
        cur = new
    return cur


# Eq. (22) carries the elemental field forward by F = F_SigmaN(x_d), and the
# Burgers vector the carried field then encircles is NOT the lattice
# translation the dislocation was defined with. Measured on the
# six-dislocation example, the circuit of Eq. (23) around each core comes out
# 0.06-0.28 A away from its lattice vector, worst at d_6 (3.115 A at
# -55.12 deg against 3.180 A at -60.00 deg). A cut whose jump is not a lattice
# translation cannot re-register: the two lips stay misfitted, and the cells
# straddling the cut take up the misfit by stretching. That is where the
# elongated cells along d_6's cut come from -- the hexagons on it run to an
# aspect of 1.41 and bonds of 2.61 A, against 1.00 and 1.836 A in the perfect
# lattice, and the two rows flanking the cut stand 3.24 A apart instead of
# 1.836 A.
#
# The remedy is exact, because the map is linear. beta is linear in b, Eq. (22)
# is linear in beta at a fixed F, and the circuit integral is linear in beta,
# so the vector fed to the elemental field and the one the carried field
# encircles are related by a 2x2 matrix,
#
#     b_encircled = M b_fed,
#
# and M is read off from two circuits, for b_fed = e_x and e_y. Feeding
# M^-1 b_lattice therefore makes the field encircle exactly b_lattice. One
# solve per dislocation per rotation, no iteration; checked against a direct
# circuit, M b agrees with it to 1e-14.
#
# What it costs conceptually: the elemental field is then the Love solution of
# a b that is NOT itself a lattice vector (for d_6, 3.250 A at -64.72 deg),
# chosen so that the field Eq. (22) actually produces encircles one. The
# pushed-forward field is what the atoms see, so that is the quantity to hold
# fixed, which is why the correction is on.
#
# On the six-dislocation example it does what it was written for. The hexagons
# straddling the cut of d_6 go from an aspect of 1.248 (max 1.410) to 1.096
# (max 1.217), against 1.084 in the bulk of the panel and 1.000 in the perfect
# lattice, and the longest bond in the whole panel falls from 2.602 A to
# 1.992 A. The cuts of d_3 and d_5 pay about 0.05 of aspect for it (1.222 ->
# 1.260 and 1.127 -> 1.195), and no bond anywhere is left above 2.03 A.
#
# What it does NOT fix is the second half of the same problem: b comes out a
# lattice vector, but it no longer lies in the plane the lattice tears along,
# and for an edge dislocation the two coincide by definition. The tee, drawn
# from b, and the glide line, traced by Eq. (29), therefore stand up to 13.5
# deg apart at d_6 (6.8-8.3 deg at d_1, d_2 and d_4), where with the
# correction off they agree to 4 deg. Closing that needs the reference plane
# to be chosen so that its material image carries the corrected b, which is a
# change to the crystallography of the reference lattice, not to this switch
# -- see TRACE_GLIDE_PLANE_ALONG_B, which measures the gap.
USE_LATTICE_BURGERS_CORRECTION = True
# Radius [A] of the Burgers circuit M is read off, and the number of points on
# it. The circuit of an elemental field is path-independent, so the radius only
# has to stay clear of the core singularity; the integrand is smooth and
# periodic, so the trapezoidal rule converges fast and few points are needed.
LATTICE_BURGERS_RADIUS = 3.0
LATTICE_BURGERS_POINTS = 2000


def _carried_burgers(crystal, d, vec, F_sigma):
    """
    oint beta_d dx of Eq. (23), for the elemental field of `d` built with `vec`
    in place of its Burgers vector and pushed forward by `F_sigma`.
    """
    vec = xp.asarray(vec, dtype=float)[:2]
    mag = float(xp.linalg.norm(vec))
    probe = _set_d(d, b=h2d([vec[0] / mag, vec[1] / mag, 0.0]),
                   be_bz=(mag, 0.0), F_sigma=F_sigma)
    r = LATTICE_BURGERS_RADIUS
    t = xp.linspace(0.0, 2.0 * xp.pi, LATTICE_BURGERS_POINTS)
    core = xp.asarray(d.position, dtype=float)[:2].reshape(1, 2)
    pts = core + r * xp.stack([xp.cos(t), xp.sin(t)], axis=1)
    dx = xp.stack([-r * xp.sin(t), r * xp.cos(t)], axis=1)
    betas = beta_rotated(
        crystal=crystal, d=probe, points=pts,
        rotation_matrix=calculate_rotation_matrix_for_vector(v=probe.b))
    return _trapezoid(xp.einsum("nij,nj->ni", betas, dx), t, axis=0)


def beta_sigma(points: xp.ndarray, crystal, d_state: DislocationsState,
               exclude_beta: Optional[Set] = None,
               return_beta: Optional[int] = None, return_all_beta: bool = False,
               debug=False):

    # Points oraz d_state (opis stanu dyslokacji): punkty są w układzie współrzędnych:
    # - zaczepionym w wstawianej dyslokacji (ostatnia dysloakacja z d_state.ds)
    # - oś OX jest styczna do wektora burgersa ostatniej dyslokacji, PRZED OBROTEM DYSLOKACJI.


    if exclude_beta is None:
        exclude_beta = {}
    n_points, dims = points.shape
    result = xp.zeros((n_points, 2, 2))

    returned_beta = None
    betas = []

    included = [i for i in range(len(d_state.ds)) if i not in exclude_beta]
    # Oblicz macierz obrotu z obecnego układu punktów / dyslokacji (patrz
    # pierwszy komentarz tej funkcji) do układu, gdzie OX jest równoległa z
    # wektorem Burgersa, i policz beta dla każdej dyslokacji.
    per_d = [
        beta_rotated(
            points=points,
            crystal=crystal,
            d=d_state.ds[i],
            rotation_matrix=calculate_rotation_matrix_for_vector(v=d_state.ds[i].b),
            push=not USE_LOCAL_F_PUSH_FORWARD,
        )
        for i in included
    ]
    if USE_LOCAL_F_PUSH_FORWARD:
        per_d = _push_forward_local(per_d)

    for i, beta in zip(included, per_d):
        # Dodaj betę do wynikowej sumy.
        result += beta
        if return_beta == i:
            returned_beta = beta
        betas.append(beta)
    if returned_beta is not None:
        return result, returned_beta
    elif return_all_beta:
        return result, betas
    else:
        return result


# The length of the Burgers vector is taken from the Miller indices the
# dislocation was DEFINED with (DislocationDef.be_bz), not recomputed from its
# current `b`. See the comment on that field: `b` is a Cartesian direction once
# the dislocation has been rotated, and reading it as Miller indices -- which is
# what utils.get_be_bz does -- mis-scales the elemental field of Eq. (18) by up
# to 20% for every dislocation that does not lie along a_1 in the frame at hand.
#
# Set to False to recover the previous behaviour, for comparison.
USE_REFERENCE_B_LENGTH = True


def get_be_bz_of(crystal, d):
    """
    (b_e, b_z) [A] of the elemental field of dislocation `d`, Eq. (18).
    """
    be_bz = getattr(d, "be_bz", None)
    if USE_REFERENCE_B_LENGTH and be_bz is not None:
        return be_bz
    return get_be_bz(crystal.cell, d.b)


def beta_rotated(crystal, d, points, rotation_matrix, dis_tolerance=DIS_TOLERANCE,
                 push=True):
    """
    Oblicza macierz b dla punktów `points`, dla dyslokacji d (używamy jej położenia)
    oraz dla macierzy obrotu do danej dyslokacji `rotation_matrix`.

    Polożenie dyslokacji: `d.position`, skalar
    Wektor b dyslokacji: `d.b`, krawędziowa: be, śrubowa: bz, skalary
    Obecny obrót dyslokacji: `rotation_matrix`: macierz o wymiarach (3, 3)
    Punkty, dla których liczymy b: `points`, macierz o wymiarach (liczba punktów, 3)

    wykonywane instrukcje:

    points := points - d.position
    points = (rotation_matrix.T * points.T).T
    b = beta(points, be, bz)
    b = rotation_matrix * b * rotation_matrix.T
    """

    if rotation_matrix is None:
        return xp.zeros((points.shape[0], 2, 2))

    be, bz = get_be_bz_of(crystal, d)
    # Przenieś do układu zaczepionego w dyslokacji (istotne np. dla d1).
    points = h2d(points) - h2d(d.position[:2]).reshape(1, -1)
    points = rotation_matrix.T.dot(points.T).T
    betas = beta(points, be=be, bz=bz)[:, :2, :2]
    rm = rotation_matrix[:2, :2].reshape(1, 2, 2)
    # KLUCZOWA INSTRUKCJA
    betas = rm @ betas @ rm.transpose((0, 2, 1))
    if not push:
        return betas
    # Eq. (35): carry the elemental field forward by the deformation the other
    # dislocations have already imposed at this one's core.
    return _push_forward(betas, getattr(d, "F_sigma", None))


def beta(x, be, bz):
    x = h2d(x)
    if len(x.shape) == 1:
        x = x[xp.newaxis, ...]

    x1 = x[..., 0]  # (n_atoms, )
    x2 = x[..., 1]  # (n_atoms, )
    x1_2 = x1 ** 2  # (n_atoms, )
    x2_2 = x2 ** 2  # (n_atoms, )
    r2 = x1_2 + x2_2 # (n_atoms, )

    # At a core r = 0, and the expressions below would be inf there -- and
    # inf * 0 a nan, which np.seterr(invalid="raise") turns into an exception
    # before the core rows can be overwritten. Hold r away from zero for the
    # arithmetic; every value computed with the substituted r is replaced by
    # the regularized one at the end.
    core_center_atoms = r2 < 1e-15  # (n_atoms, )
    r2 = xp.where(core_center_atoms, 1.0, r2)

    a = be / (4 * xp.pi * (1.0 - NU) * r2 * r2)
    # du / dx1
    b11 = (-1) * a * x2 * (
                (3.0 - 2.0 * NU) * x1_2 + (1.0 - 2.0 * NU) * x2_2)  # (natoms, )
    b21 = (-1) * a * x1 * ((1.0 - 2.0 * NU) * x1_2 + (3.0 - 2.0 * NU) * x2_2)
    b31 = (-1) * bz / (2.0 * xp.pi) * x2 / r2
    # du / dx2
    b12 = a * x1 * ((3.0 - 2.0 * NU) * x1_2 + (1.0 - 2.0 * NU) * x2_2)
    b22 = a * x2 * ((1.0 + 2.0 * NU) * x1_2 - (1.0 - 2.0 * NU) * x2_2)
    b32 = bz / (2.0 * xp.pi) * x1 / r2
    result = xp.repeat(BETA_ONES.copy()[xp.newaxis, ...], len(x1), axis=0)
    result[:, 0, 0] = b11
    result[:, 1, 0] = b21
    result[:, 2, 0] = b31
    result[:, 0, 1] = b12
    result[:, 1, 1] = b22
    result[:, 2, 1] = b32

    # Atoms exactly in the centre of a dislocation core: beta = 0, which is
    # what Sec. 5.1 extends the field to at the core, and which leaves
    # F^-1 = 1 - beta = 1, i.e. F = 1 there. (This used to be BETA_ONES, so
    # that 1 - beta was singular and F did not exist at a core.)
    result[core_center_atoms, :, :] = 0.0
    return result  # (natoms, 3, 3)


def newton_raphson_step(psis, jacs, alpha=1.0):
    """
    A single step of the Newton-Raphson scheme of Eqs. (30)-(33).

    The (2N x 2N) Jacobian of the equation set (29) is assembled from
    d Psi_d / d x_n, where (Eq. (33))

        d Psi_d/d x_d = -1,
        d Psi_d/d x_n = d/dx_n int F^{d'}_{Sigma_{N+1}} F^{-1}_{Sigma_N^d} dl
                        (d != n),

    and the correction factors read Delta x = -J^{-1} Psi.

    :param psis: a list of N residuals Psi_d (each of them a vector of length
      >= 2; only the in-plane components are taken into account)
    :param jacs: a list of N dictionaries: n -> (1, 2, 2) array with
      d (int)_i/d x_n^k; `None` means that all the off-diagonal derivatives are
      neglected (the scheme degenerates then to successive substitution)
    :param alpha: relaxation (multiplicity) factor
    :return: a list of N corrections Delta x_d (vectors of length 3)
    """
    n_prev = len(psis)
    jacobian = xp.zeros((2 * n_prev, 2 * n_prev), dtype=xp.float64)
    residual = xp.zeros(2 * n_prev, dtype=xp.float64)

    for d in range(n_prev):
        residual[2 * d:2 * d + 2] = h2d(psis[d])[:2]
        # d Psi_d / d x_d = -1
        jacobian[2 * d:2 * d + 2, 2 * d:2 * d + 2] = -xp.eye(2)
        if not jacs[d]:
            continue
        for n, value in jacs[d].items():
            if n == d:
                continue
            jacobian[2 * d:2 * d + 2, 2 * n:2 * n + 2] = \
                xp.asarray(value).reshape(2, 2)

    deltas_flat = -alpha * xp.linalg.solve(jacobian, residual)

    deltas = []
    for d in range(n_prev):
        delta = xp.zeros(3, dtype=xp.float64)
        delta[:2] = deltas_flat[2 * d:2 * d + 2]
        deltas.append(delta)
    return deltas


def dbeta(x, be, bz):
    """
    Analytic gradient of the elemental lattice distortion field
    (Eq. (18) of the paper), i.e. d beta_{ij} / d x_k.

    NOTE: this is the derivative with respect to the FIELD coordinate x.
    The derivative with respect to the dislocation position x_d
    (the one appearing in Eq. (33)) is the opposite one, since
    beta_d(x) = beta(x - x_d).

    :param x: points (n points, >= 2), local coordinate system of the
      dislocation (i.e. OX parallel to the edge component of the Burgers vector)
    :return: array (n points, 3, 3, 2), where [:, i, j, k] = d beta_{ij}/d x_k
    """
    x = h2d(x)
    if len(x.shape) == 1:
        x = x[xp.newaxis, ...]

    x1 = x[..., 0]
    x2 = x[..., 1]
    x1_2 = x1 ** 2
    x2_2 = x2 ** 2
    r2 = x1_2 + x2_2

    # At a core r = 0, and the expressions below would be inf there -- and
    # inf * 0 a nan, which np.seterr(invalid="raise") turns into an exception
    # before the core rows can be overwritten. Hold r away from zero for the
    # arithmetic; every value computed with the substituted r is replaced by
    # the regularized one at the end.
    core_center_atoms = r2 < 1e-15  # (n points, )
    r2 = xp.where(core_center_atoms, 1.0, r2)

    # be/(4 pi (1-nu) r^6)
    c = be / (4.0 * xp.pi * (1.0 - NU) * r2 * r2 * r2)
    # bz/(2 pi r^4)
    e = bz / (2.0 * xp.pi * r2 * r2)

    two_nu_r2 = 2.0 * NU * r2
    quad = 2.0 * NU * (x1_2 * x1_2 - x2_2 * x2_2)

    db11_dx1 = -2.0 * c * x1 * x2 * (two_nu_r2 - 3.0 * x1_2 + x2_2)
    db11_dx2 = c * (quad - 3.0 * x1_2 * x1_2 + 6.0 * x1_2 * x2_2 + x2_2 * x2_2)
    db21_dx1 = -c * (quad - x1_2 * x1_2 - 6.0 * x1_2 * x2_2 + 3.0 * x2_2 * x2_2)
    db21_dx2 = -2.0 * c * x1 * x2 * (two_nu_r2 + x1_2 - 3.0 * x2_2)
    db12_dx2 = 2.0 * c * x1 * x2 * (two_nu_r2 - 5.0 * x1_2 - x2_2)
    db22_dx2 = c * (quad + x1_2 * x1_2 - 6.0 * x1_2 * x2_2 + x2_2 * x2_2)
    db31_dx1 = 2.0 * e * x1 * x2
    db31_dx2 = -e * (x1_2 - x2_2)
    db32_dx2 = -2.0 * e * x1 * x2

    result = xp.zeros((len(x1), 3, 3, 2))
    result[:, 0, 0, 0] = db11_dx1
    result[:, 0, 0, 1] = db11_dx2
    result[:, 1, 0, 0] = db21_dx1
    result[:, 1, 0, 1] = db21_dx2
    result[:, 2, 0, 0] = db31_dx1
    result[:, 2, 0, 1] = db31_dx2
    # beta is a gradient of a displacement field, hence
    # d beta_{i1}/d x2 == d beta_{i2}/d x1.
    result[:, 0, 1, 0] = db11_dx2
    result[:, 0, 1, 1] = db12_dx2
    result[:, 1, 1, 0] = db21_dx2
    result[:, 1, 1, 1] = db22_dx2
    result[:, 2, 1, 0] = db31_dx2
    result[:, 2, 1, 1] = db32_dx2

    # The core singularity is regularized in the same way as in `beta`.
    result[core_center_atoms, ...] = 0.0
    return result  # (n points, 3, 3, 2)


def dbeta_rotated(crystal, d, points, rotation_matrix):
    """
    d beta_{ij}/d x_k of a single dislocation `d`, expressed in the coordinate
    system in which `points` are given (cf. `beta_rotated`).

    beta_d(x) = F [R beta(R^T (x - x_d)) R^T] F^T / det F, Eq. (35), hence
    d beta_d,ij / d x_k = F_ia F_jb R_ap R_bq R_kc d beta_pq / d x'_c / det F.

    F is constant over x, so it only multiplies the i, j indices -- the spatial
    index k is untouched.

    :return: (n points, 2, 2, 2), where [:, i, j, k] = d beta_{ij}/d x_k
    """
    if rotation_matrix is None:
        return xp.zeros((points.shape[0], 2, 2, 2))

    be, bz = get_be_bz_of(crystal, d)
    points = h2d(points) - h2d(d.position[:2]).reshape(1, -1)
    points = rotation_matrix.T.dot(points.T).T
    dbetas = dbeta(points, be=be, bz=bz)[:, :2, :2, :]  # (n, 2, 2, 2)
    rm = rotation_matrix[:2, :2]
    dbetas = xp.einsum("ia,jb,kc,nabc->nijk", rm, rm, rm, dbetas)
    F_sigma = getattr(d, "F_sigma", None)
    if not USE_EQ35_PUSH_FORWARD or F_sigma is None:
        return dbetas
    F = xp.asarray(F_sigma)[:2, :2]
    return xp.einsum("ia,jb,nabk->nijk", F, F, dbetas) / xp.linalg.det(F)


def dbeta_sigma_single(points, crystal, d_state: DislocationsState,
                       dislocation_nr: int):
    """
    d beta_n / d x of a single (n = `dislocation_nr`) dislocation of `d_state`,
    evaluated at `points`.

    :return: (n points, 2, 2, 2), where [:, i, j, k] = d beta_{ij}/d x_k
    """
    d = d_state.ds[dislocation_nr]
    rt = calculate_rotation_matrix_for_vector(v=d.b)
    return dbeta_rotated(
        points=points, crystal=crystal, d=d, rotation_matrix=rt
    )


def integrate_paths_euler_parallel_with_jacobian(x0, path_points, F1, F2, dbetas):
    """
    The same Euler integration as `integrate_paths_euler_parallel`, but it
    additionally accumulates the derivatives of the resulting line integral
    with respect to the positions of the dislocations listed in `dbetas`
    (Eq. (33) of the paper).

    d/dx_n int F_{Sigma_{N+1}} F^{-1}_{Sigma_N} dl
        = - int F_{Sigma_{N+1}} (d beta_n/d x) F_{Sigma_{N+1}} F^{-1}_{Sigma_N} dl

    (the minus sign comes from beta_n(x) = beta(x - x_n)).

    :param dbetas: a dictionary: dislocation number -> callable f(y), which
      returns (n_traj, 2, 2, 2) array of d beta_n/d x evaluated at y
    :return: (traj, jac), where jac is a dictionary:
      dislocation number -> (n_traj, 2, 2) array of d (int)_i / d x_n^k
    """
    dl_list = xp.diff(path_points, axis=1)  # (n_traj, n_steps, 2)
    n_traj, n_steps = dl_list.shape[0], dl_list.shape[1]

    traj = xp.zeros((n_traj, n_steps + 1, 2), dtype=xp.float64)
    traj[:, 0, :] = x0

    jac = {n: xp.zeros((n_traj, 2, 2), dtype=xp.float64) for n in dbetas}

    y = xp.broadcast_to(x0, (n_traj, 2)).copy()
    p = path_points[:, 0, :].copy()

    for i in range(n_steps):
        print(f"Step (with jacobian): {i}", end="\r")
        F1y = F1(y)  # (n_traj, 2, 2)
        F2p = F2(p)  # (n_traj, 2, 2)
        mat = xp.matmul(F1y, F2p)  # (n_traj, 2, 2)
        dl = dl_list[:, i, :]

        for n, dbeta_fn in dbetas.items():
            # (n_traj, 2, 2, 2): [:, i, j, k] = d beta_n,ij / d x_k
            g = dbeta_fn(y)
            # F1 (d beta_n/d x_k) F1 F2 dl, for each k
            m = xp.einsum("nia,nabk,nbc,ncj,nj->nik", F1y, g, F1y, F2p, dl)
            jac[n] = jac[n] - m

        dy = xp.einsum('nij,nj->ni', mat, dl)
        y = y + dy
        traj[:, i + 1, :] = y
        p = p + dl

    return traj, jac


def rotate_dislocation(crystal, d_state, rotated_dislocation, exclude_beta):
    """
    We are rotating according to the reference -- the currently introduced
    dislocation.

    :param reference_dislocation: introduced dislocation
    """
    bv, p = rotated_dislocation.b, rotated_dislocation.position[:2]
    bv = h2d(bv)

    p = h2d(p).reshape(1, -1)
    n_points = p.shape[0]
    BETA_ONES = broadcast_eye(2, n_points)
    betas = beta_sigma(
        points=p,
        crystal=crystal,
        d_state=d_state,
        exclude_beta=exclude_beta
    )
    F_inv = (BETA_ONES - betas)
    F = xp.linalg.inv(F_inv[0, :2, :2])
    bv = h2d(bv).squeeze()[:2]
    orig_norm = xp.linalg.norm(bv)

    # Both the Burgers vector and the trace of the extra half-plane are carried
    # by F, and BOTH have to be carried from their REFERENCE directions.
    #
    # F is the TOTAL distortion with respect to the perfect lattice, not the
    # increment brought by the insertion at hand. Carrying a direction from the
    # value it had after the previous insertion therefore re-applies the
    # deformation already contained in it, and the error accumulates: b of d_3
    # ended up 12.5 deg away from the tangent of its own glide plane after six
    # insertions, although the Burgers vector of an edge dislocation lies along
    # the cut by construction.
    #
    # `b_ref` is the reference direction, never transformed by F -- it only
    # follows changes of the coordinate frame.
    bref = getattr(rotated_dislocation, "b_ref", None)
    if bref is None:
        bref = bv
    bref = h2d(bref).squeeze()[:2]

    be_bz = getattr(rotated_dislocation, "be_bz", None)
    new_be_bz = be_bz
    if USE_LATTICE_BURGERS_CORRECTION:
        # Feed the elemental field M^-1 b_lattice instead of b_ref, so that the
        # field Eq. (22) produces encircles the lattice translation exactly.
        # `be_bz_ref` and not `be_bz` on the right-hand side: the correction is
        # recomputed from the DEFINED Burgers vector at every pass, never
        # compounded on top of the previous one.
        be_ref, bz_ref = (getattr(rotated_dislocation, "be_bz_ref", None)
                          or be_bz or (1.0, 0.0))
        b_lattice = bref / xp.linalg.norm(bref) * be_ref
        M = xp.column_stack([
            _carried_burgers(crystal, rotated_dislocation, [1.0, 0.0], d2h(F)),
            _carried_burgers(crystal, rotated_dislocation, [0.0, 1.0], d2h(F)),
        ])
        b_eff = xp.linalg.solve(M, b_lattice)
        # `b` carries the direction only; the length lives in `be_bz`.
        new_b = h2d((b_eff / xp.linalg.norm(b_eff) * orig_norm).tolist() + [0])
        new_be_bz = (float(xp.linalg.norm(b_eff)), bz_ref)
    else:
        bv_rotated = F.dot(bref)
        # Rescale the vector to the original norm.
        new_b = bv_rotated / xp.linalg.norm(bv_rotated) * orig_norm
        new_b = h2d(new_b.tolist() + [0])

    # The half-plane is a MATERIAL plane, so it stays perpendicular to b only in
    # the reference lattice: F h and F b are not perpendicular once the lattice
    # is sheared. Drawing the tee stem as b rotated by pi/2 is therefore wrong
    # wherever the shear is appreciable (~9 deg for d_3 of the six-dislocation
    # example), and that remaining obliquity of the tee is real.
    hv = xp.asarray([-bref[1], bref[0]])
    hv_rotated = F.dot(hv)
    new_h = hv_rotated / xp.linalg.norm(hv_rotated) * orig_norm
    new_h = h2d(new_h.tolist() + [0])

    # F_SigmaN(x_d) of Appendix D -- the very tensor computed above. Eq. (35)
    # needs it when this dislocation's elemental field is evaluated, so it
    # travels with the dislocation (cf. `half_plane`).
    new_d = _set_d(rotated_dislocation, b=new_b, half_plane=new_h,
                   F_sigma=d2h(F), be_bz=new_be_bz)
    # TODO po co ten obrot tutaj?
    # global_rm = get_rotation_matrix(
    #     p=p, bv=[1.0, 0.0, 0.0],
    #     crystal=crystal, d_state=d_state,
    #     exclude_beta=exclude_beta
    # )
    # Rotate
    # b = global_rm[:2, :2].dot(bv[:2]).squeeze()
    # normalize/restore the initial norm
    return new_d


def estimate_rotation_matrix_from_vector(vector):
    # normalizacja wektora (x, y)

    x, y, z = vector.squeeze()
    norm = np.sqrt(x**2 + y**2)
    if norm == 0:
        raise ValueError("The vector cannot be zero")
    x, y = x / norm, y / norm
    theta = xp.arctan2(y, x)

    return xp.array([
        [xp.cos(theta), -xp.sin(theta)],
        [xp.sin(theta), xp.cos(theta)]
    ])


def get_rotation_matrix(crystal, d_state, p, bv, exclude_beta):
    """
    Returns the given

    :param dislocation: the dislocation that causes the rotation
    :param p: point where the rotation we want to calculate
    """
    p = h2d(p).reshape(1, -1)
    n_points = p.shape[0]
    BETA_ONES = broadcast_eye(2, n_points)
    betas = beta_sigma(
        points=p,
        crystal=crystal,
        d_state=d_state,
        exclude_beta=exclude_beta
    )
    F_inv = (BETA_ONES - betas)
    F = xp.linalg.inv(F_inv[0, :2, :2])

    ba = h2d(bv).squeeze()[:2]

    ba_rotated = F.dot(ba)
    ba = ba_rotated / xp.linalg.norm(ba_rotated)
    ba_orto = xp.array([[0, -1],
                        [1, 0]]).dot(ba)
    ba_z = h2d([0, 0, 1])

    rotmatrix = xp.eye(2)
    rotmatrix[:2, 0] = ba
    rotmatrix[:2, 1] = ba_orto
    return rotmatrix


def _set_d(dislocation, **kwargs):
    """
    Creates the copy of an object the given dislocation with the given
    kwargs replaced.
    """
    return dataclasses.replace(dislocation, **kwargs)


## Glide plane
def snap_to_interplanar_midheight(atoms_local, x0, y0, window=12.0):
    """
    Moves `y0` to the mid-height between the nearest atomic plane above and the
    nearest one below it.

    The glide plane has to run BETWEEN two atomic planes -- it cuts the bonds
    joining them, and should cross each of those bonds close to its midpoint.
    The position of the core, however, is given by hand (`DislocationDef.
    position`), so its y coordinate in the local coordinate system of the
    dislocation is in general NOT the mid-height between the two planes that the
    glide plane separates. For the dislocations whose Burgers vector is not
    parallel to OX the resulting offset reaches ~0.7 A -- almost the whole
    distance to the neighbouring plane -- and the glide plane ends up running
    through the atoms instead of between them.

    :param atoms_local: atom coordinates in the local coordinate system of the
      dislocation for which the glide plane is determined
    :param x0, y0: the position of the core in that coordinate system
    """
    a = d2h(atoms_local)
    n = len(a)
    for w in (window, 2 * window, None):
        sel = np.ones(n, dtype=bool) if w is None else np.abs(a[:, 0] - x0) < w
        y = a[sel, 1]
        above = y[y > y0]
        below = y[y < y0]
        if above.size > 0 and below.size > 0:
            return 0.5 * (float(above.min()) + float(below.max()))
    # No atoms on one of the sides -- leave the core height unchanged.
    return y0


def _cut_side(cut, points):
    """
    Tells, for every point, on which side of a cut it lies: +1, -1, or 0 when
    the point is not separated by that cut at all.

    A cut is a half-surface ending at the dislocation core: past that end the
    material is continuous, so a point whose nearest place on the polyline is
    the core vertex itself is reported as 0 and matches both sides.

    :param cut: the cut polyline, (n, >=2)
    :param points: the points to classify, (m, >=2)
    """
    c = d2h(cut)
    c = c.reshape(-1, c.shape[-1])[:, :2]
    p = d2h(points)
    p = p.reshape(-1, p.shape[-1])[:, :2]

    p0 = c[:-1]
    seg = c[1:] - p0
    seg_len2 = np.maximum(np.sum(seg ** 2, axis=1), 1e-12)
    w = p[:, None, :] - p0[None, :, :]
    t = np.sum(w * seg[None], axis=2) / seg_len2[None]
    delta = w - np.clip(t, 0.0, 1.0)[:, :, None] * seg[None]
    nearest = np.argmin(np.linalg.norm(delta, axis=2), axis=1)
    rows = np.arange(len(p))
    normal = np.stack([-seg[:, 1], seg[:, 0]], axis=1)
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    side = np.sign(np.sum(delta[rows, nearest] * normal[nearest], axis=1))
    # `get_glide_plane` traces the cut from the far margin towards the core, so
    # the core is the LAST vertex; anything projecting past it is not cut.
    beyond_core = (nearest == len(seg) - 1) & (t[:, -1] > 1.0)
    side[beyond_core] = 0.0
    return side


def _smooth_within_regions(du, regions, n_smooth):
    """
    Moving average along a polyline, restarted at every region boundary.

    `regions` holds, per vertex, the side of every cut that tears the polyline
    (see `_cut_side`). Smoothing across such a boundary would put back exactly
    the step that the cut-aware weighting was introduced to keep sharp.
    """
    if regions.size:
        bounds = np.flatnonzero(np.any(regions[1:] != regions[:-1], axis=1)) + 1
    else:
        bounds = np.zeros(0, dtype=int)
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(du)]))
    kernel = np.ones(n_smooth) / n_smooth
    result = du.copy()
    for start, end in zip(starts, ends):
        block = du[start:end]
        if len(block) <= n_smooth:
            continue
        padded = np.pad(block, ((n_smooth // 2, n_smooth // 2), (0, 0)),
                        mode="edge")
        result[start:end] = np.stack(
            [np.convolve(padded[:, k], kernel, mode="valid")[:len(block)]
             for k in range(2)], axis=1)
    return result


def displace_glide_plane(glide_plane, atoms_local, u_atoms, sigma=2.0,
                         n_smooth=5, other_cuts=None):
    """
    Carries the glide plane from the configuration in which it was determined
    into the configuration obtained AFTER the currently inserted dislocation is
    applied. Intended for presentation purposes only.

    `find_glide_plane` traces the glide plane in the configuration produced by
    the dislocations inserted EARLIER -- the field of the dislocation that is
    being inserted cannot be taken into account there, since it is exactly the
    field that creates the cut. The atoms, on the other hand, are drawn after
    that dislocation is applied, so the glide plane determined this way is drawn
    in a configuration it does not belong to.

    Once the dislocation is inserted, the cut surface splits into two lips that
    slip by the Burgers vector with respect to each other, so a single line can
    only represent the surface half-way between them. That surface is displaced
    by the mean of the displacements of the material just above and just below
    the cut: the slip is tangent to the glide plane, so it cancels in the mean,
    and what is left is the (continuous) normal displacement.

    Here that mean is evaluated from the atoms themselves. Each side of the cut
    contributes a Gaussian-weighted mean of the atom displacements, the weight
    being exp(-d^2/2 sigma^2) in the distance d from the vertex to the atom.
    `sigma` is about one nearest-neighbour distance, so the row of atoms
    bounding the cut dominates while the weights still vary continuously as the
    vertex advances.

    Taking the single NEAREST atom on each side instead -- as this function used
    to do -- makes the result piecewise constant: the same pair of atoms stays
    nearest for about one atomic spacing and then switches, so the polyline
    comes out as a staircase whose risers are plainly visible in the figures.
    With a vertex spacing of 0.1 A the slope of such a polyline swings by ~11
    deg, whereas the mid-lip surface of an isolated edge dislocation really
    bends by only ~1 deg (it follows u_y ~ -b(1-2nu)/(4 pi (1-nu)) ln r).

    :param glide_plane: the glide plane polyline, local coordinate system
    :param atoms_local: atom coordinates before the insertion, local coordinates
    :param u_atoms: displacements of those atoms, local coordinate system
    A glide plane is a material surface, so a cut made by ANOTHER dislocation
    tears it: the material on the two sides of that cut slips by the Burgers
    vector, and the glide plane inherits a step of the same size. Averaging over
    atoms taken from both sides of such a cut spreads that step over ~sigma,
    which is what makes it look like a smooth bend rather than a slip. Passing
    those cuts as `other_cuts` restricts every vertex to the atoms lying on its
    own side of each of them, and the step comes out as sharp as the vertex
    spacing allows.

    :param sigma: width [A] of the weighting kernel along the cut
    :param other_cuts: polylines of the cuts that tear this glide plane, in the
      same coordinate system and the same configuration as `atoms_local`
    """
    g = d2h(glide_plane)
    g = g.reshape(-1, g.shape[-1])
    a = d2h(atoms_local)[:, :2]
    u = d2h(u_atoms)[:, :2]

    # Signed distance of every atom from the polyline (positive == above).
    p0 = g[:-1, :2]
    seg = g[1:, :2] - p0
    seg_len2 = np.maximum(np.sum(seg ** 2, axis=1), 1e-12)
    w = a[:, None, :] - p0[None, :, :]
    t = np.clip(np.sum(w * seg[None], axis=2) / seg_len2[None], 0.0, 1.0)
    delta = w - t[:, :, None] * seg[None]
    dist = np.linalg.norm(delta, axis=2)
    nearest_seg = np.argmin(dist, axis=1)
    rows = np.arange(len(a))
    normal = np.stack([-seg[:, 1], seg[:, 0]], axis=1)
    normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    side = np.sign(np.sum(delta[rows, nearest_seg] * normal[nearest_seg], axis=1))

    # For every vertex: the nearest atom above and the nearest atom below.
    d_vertex = np.linalg.norm(g[:, None, :2] - a[None, :, :], axis=2)
    above = side > 0
    below = side < 0
    if not np.any(above) or not np.any(below):
        return glide_plane
    # Which atoms a vertex is allowed to average over: only those on its own
    # side of every cut that tears this glide plane.
    admissible = None
    regions = np.zeros((len(g), 0))
    if other_cuts:
        atom_sides = np.stack([_cut_side(c, a) for c in other_cuts], axis=1)
        regions = np.stack([_cut_side(c, g) for c in other_cuts], axis=1)
        admissible = np.all(
            (regions[:, None, :] == atom_sides[None, :, :])
            | (regions[:, None, :] == 0) | (atom_sides[None, :, :] == 0),
            axis=2)

    def side_mean(mask):
        base = np.exp(-0.5 * (d_vertex / sigma) ** 2) * mask[None, :]
        w = base if admissible is None else base * admissible
        total = np.sum(w, axis=1, keepdims=True)
        # A vertex sitting right on another cut can be left without a single
        # atom on its own side; there the unrestricted mean is the best
        # available estimate.
        starved = total[:, 0] < 1e-6 * np.maximum(np.sum(base, axis=1), 1e-30)
        if np.any(starved):
            w = np.where(starved[:, None], base, w)
            total = np.sum(w, axis=1, keepdims=True)
        return (w @ u) / np.maximum(total, 1e-30)

    du = 0.5 * (side_mean(above) + side_mean(below))

    # Moving average along the polyline, but never across a cut.
    if n_smooth > 1 and len(du) > n_smooth:
        du = _smooth_within_regions(du, regions, n_smooth)

    result = g.copy()
    result[:, :2] = g[:, :2] + du
    return h2d(result)


# Trace the DRAWN glide plane tangent to `b` at the core (see the comment
# inside get_glide_plane) instead of tangent to F e_1. The curve the lattice
# graph is split along is left alone either way -- `displace` now keeps the
# two apart -- so turning this on moves no atom: checked, the configuration
# comes out identical with the switch on and with it off.
#
# It closes some of the angle between the tee, drawn from `b`, and the glide
# line: 14.1 -> 7.6 deg at d_6 and 9.2 -> 7.8 deg at d_4. It still ships off,
# because the measurement it makes possible says the mismatch is not a drawing
# fault. A cut runs BETWEEN two atomic rows, and the curve traced tangent to
# `b` does not: it comes within 0.034 A of an atom at d_6, 0.21 A at d_1 and
# 0.33 A at d_5, where the curve of Eq. (29) keeps 0.51-0.80 A. The lattice
# tears along F b_ref, so that is where the drawn line belongs.
#
# What the angle really measures is a property of
# USE_LATTICE_BURGERS_CORRECTION: it buys an exactly lattice-valued Burgers
# vector, Eq. (23), at the price of that vector no longer lying in the plane
# the lattice tears along. For an edge dislocation the two coincide by
# definition, so the correction is not complete as it stands -- the reference
# glide plane would have to be chosen so that its material image carries the
# corrected `b`, and in the reference lattice that plane is fixed by
# crystallography. This switch is kept as the diagnostic that shows it.
TRACE_GLIDE_PLANE_ALONG_B = False


def get_glide_plane(crystal, d_state, dislocation_nr, margin=45, debug=False,
                    atoms_local=None, normal_from_b=False, exclude_beta=None):
    """
    :param exclude_beta: the dislocations whose field the cut is traced
      without. It is the dislocation itself, and any dislocation sharing its
      core -- the cut of a coincident pair is the cut of the single
      dislocation the two stand for, cf. `_same_core_groups`.
    """
    if exclude_beta is None:
        exclude_beta = {dislocation_nr}
    d_n = d_state.ds[dislocation_nr]
    # NOTE: y0 must be determined for the system located in d2
    f21 = []
    f22 = []
    ts = []
    bs21 = []
    bs22 = []
    # Eq. (29) traces the material image of the reference plane X^2 = const,
    # whose tangent is F e_1 -- the direction the REFERENCE glide direction is
    # carried to. That is the Burgers direction only while `b` is itself
    # F b_ref, which is what rotate_dislocation produces with the lattice
    # correction off. With it on, `b` is the direction of M^-1 b_lattice
    # instead, and the plane traced from F e_1 is no longer tangent to it: the
    # tee, drawn from `b`, and the glide line, drawn from this curve, come
    # apart by up to 14 deg.
    #
    # The plane is therefore traced as the image of the reference plane
    # n . X = const, with n fixed at the core so that the image is tangent to
    # `b` there, i.e. n perpendicular to F^-1 b. Writing F^-1 = 1 - beta_Sigma,
    # the condition n . (F^-1 dx) = 0 gives
    #
    #     dx^2 / dx^1 = -(n . F^-1 e_1) / (n . F^-1 e_2),
    #
    # which is Eq. (29) again for n = e_2. The reduction is exact: with the
    # correction off, F^-1 b is parallel to e_1, so n is e_2 and the formula
    # below is the old one term for term.
    normal = np.asarray([0.0, 1.0])
    if normal_from_b:
        core_pt = np.asarray(d2h(d_n.position), dtype=float)[:2].reshape(1, -1)
        core_beta = d2h(beta_sigma(points=core_pt, crystal=crystal,
                                   d_state=d_state,
                                   exclude_beta=exclude_beta)).squeeze()
        b_loc = np.asarray(d2h(d_n.b), dtype=float)[:2]
        b_loc = b_loc / max(np.linalg.norm(b_loc), 1e-12)
        ref_dir = (np.eye(2) - core_beta).dot(b_loc)
        normal = np.asarray([-ref_dir[1], ref_dir[0]])
        normal = normal / max(np.linalg.norm(normal), 1e-12)

    def func(t, y):
        point = np.asarray([t, y.item()]).reshape(1, -1)
        betas, all_betas = beta_sigma(
            points=point,
            crystal=crystal,
            d_state=d_state,
            exclude_beta=exclude_beta,
            return_all_beta=True,
        )
        betas = d2h(betas).squeeze()
        F_inv = np.eye(2) - betas
        ts.append(t)
        f21.append(betas[1, 0])
        f22.append(betas[1, 1])
        bs21.append(tuple([b.squeeze()[1, 0] for b in all_betas]))
        bs22.append(tuple([b.squeeze()[1, 1] for b in all_betas]))

        num = normal.dot(F_inv[:, 0])
        den = normal.dot(F_inv[:, 1])
        return -np.asarray([num / den])
    position = d_n.position
    if isinstance(position, xp.ndarray):
        position = d2h(position)
    position = np.asarray(position).copy()
    # Just don't start too close to the current dislocation
    x0, y0, _ = np.squeeze(position)
    # The glide plane must separate two atomic planes, not cut through one of
    # them -- see snap_to_interplanar_midheight().
    if atoms_local is not None:
        y0 = snap_to_interplanar_midheight(atoms_local, x0=x0, y0=y0)
    # TODO: rotate according to the burgers vector (this will not work for e.g. b = (1, 1, 0))
    t_span = (x0, -margin)

    # TODO zmienic ponizsze tak, zeby bylo bardziej ogolne
    ode_res = scipy.integrate.solve_ivp(
        func,
        t_span=t_span, y0=[y0],
        method="BDF",
        rtol=1e-8, atol=1e-10, max_step=1e-1
    )
    n_points = len(ode_res.t)
    result = np.zeros((n_points, 3))
    # left side
    result[:, 0] = np.flip(np.squeeze(ode_res.t))
    result[:, 1] = np.flip(np.squeeze(ode_res.y))
    return result


def find_glide_plane(crystal, d_state, dislocation_nr, margin=45, debug=False,
                     atoms_local=None, normal_from_b=False, exclude_beta=None):
    return h2d(get_glide_plane(crystal=crystal, d_state=d_state,
                               dislocation_nr=dislocation_nr,
                               margin=margin, debug=debug,
                               atoms_local=atoms_local,
                               normal_from_b=normal_from_b,
                               exclude_beta=exclude_beta))


def calculate_energies(l, local_coordinates, d_state):
    """
    local_coordinates: atom coordinates in the current local coordinate system (i.e. for the currently inserted dislocation)
    """
    c12 = 160
    c44 = 81
    c11 = c12 + 2 * c44

    C = np.asarray([
        [c11, c12, 0],
        [c12, c11, 0],
        [0, 0, c44]
    ])
    energies = []
    for i, c in enumerate(local_coordinates):

        c = c[:2].reshape(1, -1)
        F = get_F(points=c, crystal=l, d_state=d_state, exclude_beta={})
        # F = (1-beta_\Sigma)^{-1}

        # beta_{\Sigma} = \Sigma \beta
        # R beta(R^T x ) R^T

        R, U = scipy.linalg.polar(d2h(F).squeeze())
        # F = RU
        eps = U - np.eye(2)
        # epsilon = U - 1
        eps_xx = eps[0, 0]
        eps_yy = eps[1, 1]
        gamma_xy = eps[0, 1] + eps[1, 0]

        # [eps_xx, eps_yy, gamma_xy]
        v = np.asarray([eps_xx, eps_yy, gamma_xy]).reshape(1, 3)
        E = 0.5 * (v @ C) @ v.T
        energies.append(E.squeeze())
    return np.asarray(energies)


def calculate_stress(l, local_coordinates, d_state):
    """
    local_coordinates: atom coordinates in the current local coordinate system (i.e. for the currently inserted dislocation)
    """
    c12 = 160
    c44 = 81
    c11 = c12 + 2 * c44

    C = np.asarray([
        [c11, c12, 0],
        [c12, c11, 0],
        [0, 0, c44]
    ])
    sigmas = []
    for i, c in enumerate(local_coordinates):

        c = c[:2].reshape(1, -1)
        F = get_F(points=c, crystal=l, d_state=d_state, exclude_beta={})
        # F = (1-beta_\Sigma)^{-1}

        # beta_{\Sigma} = \Sigma \beta
        # R beta(R^T x ) R^T

        R, U = scipy.linalg.polar(d2h(F).squeeze())
        # F = RU
        eps = U - np.eye(2)
        # epsilon = U - 1
        eps_xx = eps[0, 0]
        eps_yy = eps[1, 1]
        gamma_xy = eps[0, 1] + eps[1, 0]

        # v = [eps_xx, eps_yy, gamma_xy]
        v = np.asarray([eps_xx, eps_yy, gamma_xy]).reshape(1, 3)
        # Biot stress
        # 1/2 * (C * v) + (v^T * C)
        sigma = 0.5 * (C @ v.T) + (v @ C)
        sigmas.append(sigma.squeeze())
    return np.asarray(sigmas)


def get_integration_path_via_energy(
        x_o, x_dash, d_state, energies, atom_local_coordinates, n_points=30000,
        excluded_dislocations=None,
        glide_plane=None,
        lattice=None,
    ):
    """
    Finds the integral path based on the energies in each node.
    NOTE! the lattice.coordinates are in the GLOBAL COORDINATE System;
    use local_coordinates to use the correct coordinate system
    """
    assert not excluded_dislocations, "this function can be used only for atoms"
    assert lattice, "lattice is required to calculate integration path via energy"

    d_n = d_state.ds[-1]

    # Initially assume straight line.
    direction = xp.sign(x_dash.squeeze()[1] - h2d(d_n.position)[1])
    if glide_plane is not None:
        gp_l, gp_r = np.min(glide_plane[:, 0]), np.max(glide_plane[:, 0])
        xx = x_dash.squeeze()[0]

        if xx > gp_l and xx < gp_r:
            x_dist = np.abs(glide_plane[:, 0] - x_dash.squeeze()[0])
            if np.min(x_dist) >= 1:
                print(gp_l)
                print(gp_r)
                print(xx)
            assert np.min(x_dist) < 1
            idx = np.argmin(x_dist)
            y_closest = glide_plane[idx, 1]
            direction = xp.sign(x_dash.squeeze()[1] - y_closest)

    if direction == 0:
        # The target lies exactly on the cut of the dislocation being inserted,
        # which happens e.g. when two cores coincide. The displacement is
        # two-valued there -- it jumps by b across the cut -- so the geometry
        # offers no side to read off. Integrate from the +OY side; which branch
        # of the displacement that picks is the choice of the cut itself.
        direction = xp.asarray(1.0)

    x_o = h2d(x_o)[:2]
    x_dash = h2d(x_dash)[:2]

    # remove from the lattice all atoms that are above/below the glide plane
    c = h2d(atom_local_coordinates)[:, :2]
    c = xp.ascontiguousarray(c)

    c, energies, edges = filter_lattice_by_curve(
        curve=glide_plane, coordinates=c, edges=lattice.bonds, weights=energies,
        direction=direction)

    # Find the index of the atom closest to the x_dash
    dists = xp.linalg.norm(c - x_dash.reshape(1, -1), axis=1)
    closest_x_dash = xp.argmin(dists)  # index

    # Find the index of the atom on the right side of x_o that is closest to x_dash
    c_right = c.copy()
    c_right[xp.argwhere(c[:, 0] <= 0)] = -xp.inf
    dists = xp.linalg.norm(c_right - x_o.reshape(1, -1), axis=1)
    closest_x_o = xp.argmin(dists)  # index

    # Find the shortest path between closest_x_dash and closest_x_o
    path = dijkstra_vertex_weights_scipy(
        weights=d2h(energies),
        # vertices=np.arange(c.shape[0]),
        edges=d2h(edges),
        start=d2h(closest_x_o),
        end=d2h(closest_x_dash),
    )

    points = []
    # include x_o and x_dash
    if not xp.isclose(xp.linalg.norm(x_o.squeeze() - closest_x_o.squeeze()), 0):
        points.append(x_o)

    for i in path:
        points.append(c[i])

    if not xp.isclose(xp.linalg.norm(x_dash.squeeze() - closest_x_dash.squeeze()), 0):
        points.append(x_dash)

    points = xp.stack(points)
    points = h2d(interpolate_path(d2h(points), n_points=n_points))
    return points


def get_integration_path_via_energy_always_direction(
        x_o, x_dash, d_state, energies, atom_local_coordinates, n_points=30000,
        excluded_dislocations=None,
        glide_plane=None,
        lattice=None,
        direction=None
    ):
    """
    Finds the integral path based on the energies in each node.
    NOTE! the lattice.coordinates are in the GLOBAL COORDINATE System;
    use local_coordinates to use the correct coordinate system
    """
    assert not excluded_dislocations, "this function can be used only for atoms"
    assert lattice, "lattice is required to calculate integration path via energy"

    d_n = d_state.ds[-1]

    # Initially assume straight line.
    direction = xp.sign(x_dash.squeeze()[1] - h2d(d_n.position)[1])
    if glide_plane is not None:
        gp_l, gp_r = np.min(glide_plane[:, 0]), np.max(glide_plane[:, 1])
        xx = x_dash.squeeze()[0]

        if xx > gp_l and xx < gp_r:
            x_dist = np.abs(glide_plane[:, 0] - x_dash.squeeze()[0])
            assert np.min(x_dist) < 1
            idx = np.argmin(x_dist)
            y_closest = glide_plane[idx, 1]
            direction = xp.sign(x_dash.squeeze()[1] - y_closest)

    if direction == 0:
        # The target lies exactly on the cut of the dislocation being inserted,
        # which happens e.g. when two cores coincide. The displacement is
        # two-valued there -- it jumps by b across the cut -- so the geometry
        # offers no side to read off. Integrate from the +OY side; which branch
        # of the displacement that picks is the choice of the cut itself.
        direction = xp.asarray(1.0)

    x_o = h2d(x_o)[:2]
    x_dash = h2d(x_dash)[:2]

    # remove from the lattice all atoms that are above/below the glide plane
    c = h2d(atom_local_coordinates)[:, :2]
    c = xp.ascontiguousarray(c)

    c, energies, edges = filter_lattice_by_curve(
        curve=glide_plane, coordinates=c, edges=lattice.bonds, weights=energies,
        direction=direction)


    # Find the index of the atom closest to the x_dash
    dists = xp.linalg.norm(c - x_dash.reshape(1, -1), axis=1)
    closest_x_dash = xp.argmin(dists)  # index

    # Find the index of the atom on the right side of x_o that is closest to x_dash
    c_right = c.copy()
    c_right[xp.argwhere(c[:, 0] <= 0)] = -xp.inf
    dists = xp.linalg.norm(c_right - x_o.reshape(1, -1), axis=1)
    closest_x_o = xp.argmin(dists)  # index

    # Find the shortest path between closest_x_dash and closest_x_o
    path = dijkstra_vertex_weights_scipy(
        weights=d2h(energies),
        # vertices=np.arange(c.shape[0]),
        edges=d2h(edges),
        start=d2h(closest_x_o),
        end=d2h(closest_x_dash),
    )

    points = []
    # include x_o and x_dash
    if not xp.isclose(xp.linalg.norm(x_o.squeeze() - closest_x_o.squeeze()), 0):
        points.append(x_o)
    for i in path:
        points.append(c[i])

    if not xp.isclose(xp.linalg.norm(x_dash.squeeze() - closest_x_dash.squeeze()), 0):
        points.append(x_dash)

    points = xp.stack(points)
    points = h2d(interpolate_path(d2h(points), n_points=n_points))
    return points


def dijkstra_vertex_weights(weights, vertices, edges, start, end):
    """
    weights:  np.ndarray (n,) - wagi wierzchołków (float)
    vertices: np.ndarray (n,) - indeksy wierzchołków (0..n-1)
    edges:    np.ndarray (m, 2) - krawędzie nieskierowane
    start:    int - wierzchołek startowy
    end:      int - wierzchołek końcowy
    """

    n = len(vertices)
    start = start.item()
    end = end.item()

    # lista sąsiedztwa
    adj = [[] for _ in range(n)]
    for u, v in edges:
        u = u.item()
        v = v.item()
        adj[u].append(v)
        adj[v].append(u)

    # inicjalizacja
    dist = xp.full(n, xp.inf)
    prev = xp.full(n, -1, dtype=int)

    dist[start] = weights[start]

    pq = [(dist[start], start)]  # (koszt, wierzchołek)

    while pq:
        current_dist, u = heapq.heappop(pq)

        if current_dist > dist[u]:
            continue

        if u == end:
            break

        for v in adj[u]:
            new_dist = dist[u] + weights[v]
            if new_dist < dist[v]:
                dist[v] = new_dist
                prev[v] = u
                heapq.heappush(pq, (new_dist, v))

    # odtwarzanie ścieżki
    if dist[end] == xp.inf:
        return []  # brak ścieżki

    path = []
    v = end
    while v != -1:
        path.append(v)
        v = prev[v]

    return path[::-1]


def dijkstra_vertex_weights_scipy(weights, edges
                                  , start, end):
    n = len(weights)

    row = edges[:, 0]
    col = edges[:, 1]
    data = weights[col]

    # graf nieskierowany → dodajemy obie strony
    row = np.concatenate([row, col])
    col = np.concatenate([col, row[:len(edges)]])
    data = np.concatenate([data, weights[row[:len(edges)]]])

    graph = csr_matrix((data, (row, col)), shape=(n, n))

    dist, predecessors = dijkstra(
        graph,
        directed=False,
        indices=start,
        return_predecessors=True
    )

    if np.isinf(dist[end]):
        return []

    # rekonstrukcja ścieżki
    path = []
    v = end
    while v != -9999:
        path.append(v)
        v = predecessors[v]

    path.reverse()
    return path


def filter_lattice_by_curve(curve, coordinates, edges, weights, direction):
    """
    Filtruje punkty p względem krzywej c, usuwając punkty powyżej lub poniżej krzywej.

    Parametry:
        c : ndarray (m, 2)
            Współrzędne krzywej (x, y)
        p : ndarray (n, 2)
            Współrzędne punktów
        edges : ndarray (n, 2)
            krawędzie w grafie

        keep : str
            'below'  -> zachowuje punkty poniżej krzywej
            'above'  -> zachowuje punkty powyżej krzywej

    Zwraca:
        filtered_points : ndarray
            Przefiltrowane punkty
    """

    Px, Py = coordinates[:, 0], coordinates[:, 1]
    Cx, Cy = curve[:, 0], curve[:, 1]

    idx = xp.argsort(Cx)
    Cx_sorted = Cx[idx]
    Cy_sorted = Cy[idx]

    Px = xp.ascontiguousarray(Px)
    Cx_sorted = xp.ascontiguousarray(Cx_sorted)
    Cy_sorted = xp.ascontiguousarray(Cy_sorted)
    curve_y = xp.interp(Px, Cx_sorted, Cy_sorted)

    if direction == -1:
        mask = Py < curve_y
    elif direction == 1:
        mask = Py > curve_y
    else:
        raise ValueError(f"Invalid direction: {direction}")

    weights = weights.copy()
    edges = h2d(edges.copy())
    # Make the unmasked vertices unachievable

    weights[xp.logical_not(mask)] = np.inf
    coordinates[np.logical_not(mask)] = h2d([xp.inf, xp.inf])

    # Indices of atoms that should be kept connected.
    mask_idx = h2d(list(set(np.argwhere(mask).squeeze().tolist())))
    # We keep only bonds where all atoms are available.
    mask = xp.isin(edges[:, 0], mask_idx) & xp.isin(edges[:, 1], mask_idx)
    edges = edges[mask]
    return coordinates, weights, edges
