"""
Taking an insertion back, and putting the dislocation somewhere else.

Starts from the configuration of 2_dislocations_merge.py -- d_1 and d_2 put
into ONE core, where together they are the single dislocation
1/3[-2 1 1 0] -- and then

  1. takes the insertion of d_2 back, by integrating Eq. (30) backwards (see
     revert.py).  What has to come out is the lattice as it was with d_1 alone,
     which the forward run still holds, so the revert can be measured against
     it atom by atom;

  2. puts d_2 back in two unit cells away from d_1, in the -60 deg direction.
     b_2 = 1/3[-1 2 -1 0] is [0 1 0] here and points at 120 deg, so -60 deg is
     along -b_2: moving d_2 there is a glide of two Burgers vectors along its
     own glide plane, and this time it is cut along that plane (the frame of
     the insertion follows its own b) instead of along the glide plane of the
     sum, which is what held the coincident pair together.

Run:
    PYTHONPATH=<repo>:<repo>/examples/article2026 python 2_dislocations_revert.py

The forward part is cached in `revert_base_*.pkl`; pass --reuse <file> to skip
it and go straight to the revert.
"""
import argparse
import pickle
from datetime import datetime

import numpy as np
import importlib

import wurtzite as wzt

from dislocations import *
import revert as rv

merge = importlib.import_module("2_dislocations_merge")

np.seterr(invalid="raise")

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
prefix = f"2_dislocations_revert_{timestamp}"

# Two unit cells at -60 deg, i.e. -2 a_2: a_2 = [0 1 0] points at 120 deg, so
# this is a glide of d_2 by two Burgers vectors along its own glide plane.
_A2 = np.asarray(merge.l0.cell.to_cartesian_indices(np.asarray([0, 1, 0])),
                 dtype=float)
MOVE = -2.0 * _A2


def _report(name, a, b):
    """How far apart two lattices are, after the rigid part is removed."""
    a = np.asarray(a.coordinates, dtype=float)
    b = np.asarray(b.coordinates, dtype=float)
    raw = np.linalg.norm(a - b, axis=1)
    shift = (b - a).mean(axis=0)
    rel = np.linalg.norm((a + shift) - b, axis=1)
    print(f"    {name}: mean {raw.mean():.4f} A, max {raw.max():.4f} A "
          f"(rigid shift ({shift[0]:+.4f}, {shift[1]:+.4f}) A removed: "
          f"mean {rel.mean():.4f} A, max {rel.max():.4f} A)")
    return raw, rel


def forward():
    """d_1 alone, then d_2 into its core -- the merge example, verbatim."""
    d1 = wzt.model.DislocationDef(
        label="$d_1$", b=merge.B_1, position=list(merge.D1_POSITION),
        plane=(0, 0, 1), color=merge.COLORS[0], glide_plane_b=merge.GLIDE_B)
    print("=== inserting d_1 (240 deg), cut along the 180 deg glide plane")
    log1, l1 = merge.insert(merge.l0, [], d1)
    ds1 = log1.last_d_state.ds

    print("=== inserting d_2 (120 deg) into the core of d_1")
    x2, log2, l2, passes, gap = merge.solve_d2_position(
        l1, ds1, merge.core_of(ds1[0]))
    d2 = wzt.model.DislocationDef(
        label="$d_2$", b=merge.B_2, position=list(x2) + [0.0],
        plane=(0, 0, 1), color=merge.COLORS[1], glide_plane_b=merge.GLIDE_B)
    print(f"    the pair shares one core to {gap:.2e} A after {passes} pass(es)")
    # The revert needs three things out of the log -- the state before, the
    # state after and the cut carried into the deformed configuration. The
    # integration paths are ~100 MB and display only, so they are dropped
    # before the log is cached.
    log2.integration_paths = [None] * len(log2.integration_paths)
    log2.energies = [None] * len(log2.energies)
    return dict(l1=l1, ds1=ds1, plane1=log1.last_glide_planes_displaced[-1],
                l2=l2, log2=log2, d2=d2, x2=np.asarray(x2))


def main(args):
    if args.reuse:
        with open(args.reuse, "rb") as f:
            base = pickle.load(f)
        print(f"Reusing the forward run from {args.reuse}")
    else:
        base = forward()
        with open(f"revert_base_{timestamp}.pkl", "wb") as f:
            pickle.dump(base, f)

    l1, ds1, l2, log2, d2 = (base["l1"], base["ds1"], base["l2"],
                             base["log2"], base["d2"])
    ds2 = log2.last_d_state.ds
    cores = [merge.core_of(d) for d in ds2]

    # --- 1. take the insertion of d_2 back -------------------------------
    print("=== reverting the insertion of d_2, Eq. (30) backwards")
    l_rev, kept, u_rev = rv.revert(
        l2, log2, d2, n_points=merge.n_points,
        bond_tolerance=merge.gp_bond_tolerance)
    print(f"    backward displacement: mean "
          f"{np.linalg.norm(u_rev, axis=1).mean():.4f} A, max "
          f"{np.linalg.norm(u_rev, axis=1).max():.4f} A")
    print("=== the reverted lattice against the lattice d_1 alone gave")
    _report("atom positions", l_rev, l1)
    print(f"    rings around the core: "
          f"{merge.ring_census(l_rev, merge.core_of(kept[0]))} "
          f"(d_1 alone: {merge.ring_census(l1, merge.core_of(ds1[0]))})")
    # The state of what is left: d_1 alone, at the position it held before
    # d_2 went in.
    state_rev = DislocationsState(
        ds=list(kept), ds_rt=list(log2.d_states[0].ds_rt[:len(kept)]))
    b_rev = merge.burgers_of(l_rev, state_rev, dislocation_nr=0)
    print(f"    b encircled around the core that is left: "
          f"({b_rev[0]:.4f}, {b_rev[1]:.4f}), "
          f"|b| = {np.linalg.norm(b_rev):.4f} A, "
          f"{np.degrees(np.arctan2(b_rev[1], b_rev[0])) % 360:.2f} deg")

    merge.draw(l_rev, kept, [base["plane1"]], [merge.core_of(kept[0])],
               f"{prefix}_1_reverted")

    # --- 2. put d_2 back two unit cells away, at -60 deg ------------------
    new_position = np.asarray(merge.core_of(kept[0])) + MOVE[:2]
    print(f"=== inserting d_2 again at ({new_position[0]:.4f}, "
          f"{new_position[1]:.4f}), i.e. {np.linalg.norm(MOVE[:2]):.4f} A at "
          f"{np.degrees(np.arctan2(MOVE[1], MOVE[0])):.1f} deg from d_1")
    d2_moved = wzt.model.DislocationDef(
        label="$d_2$", b=merge.B_2, position=list(new_position) + [0.0],
        plane=(0, 0, 1), color=merge.COLORS[1])
    log3, l3 = merge.insert(l_rev, kept, d2_moved)
    ds3 = log3.last_d_state.ds
    cores3 = [merge.core_of(d) for d in ds3]
    print("    cores: " + ", ".join(f"({c[0]:.4f}, {c[1]:.4f})" for c in cores3)
          + f"; {np.linalg.norm(cores3[0] - cores3[1]):.4f} A apart")
    for i, d in enumerate(ds3):
        b = merge.burgers_of(l3, log3.last_d_state, dislocation_nr=i,
                             radius=4.0)
        print(f"    b encircled around {d.label}: ({b[0]:.4f}, {b[1]:.4f}), "
              f"|b| = {np.linalg.norm(b):.4f} A, "
              f"{np.degrees(np.arctan2(b[1], b[0])) % 360:.2f} deg")
        print(f"      rings: {merge.ring_census(l3, cores3[i], radius=8.0)}")

    merge.draw(l3, ds3, log3.last_glide_planes_displaced, cores3,
               f"{prefix}_2_moved")
    merge.draw(l2, ds2, log2.last_glide_planes_displaced, cores,
               f"{prefix}_0_pair")

    with open(f"revert_state_{timestamp}.pkl", "wb") as f:
        pickle.dump({
            "l": [l2, l_rev, l3],
            "dislocations": [ds2, kept, ds3],
            "glide_planes": [list(log2.last_glide_planes_displaced),
                             [base["plane1"]],
                             list(log3.last_glide_planes_displaced)],
            "u_revert": u_rev,
            "move": MOVE,
            "colors": merge.COLORS,
        }, f)
    print(f"State written to revert_state_{timestamp}.pkl")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--reuse", default=None,
                   help="a revert_base_*.pkl from an earlier run")
    main(p.parse_args())
