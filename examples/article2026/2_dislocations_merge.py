"""
Two dislocations inserted one after the other into the SAME core, so that what
comes out of the superposition of their elemental fields is one dislocation.

    d_1: b_1 = 1/3[1 1 -2 0]  -- [-1 -1 0] here, at 240 deg
    d_2: b_2 = 1/3[-1 2 -1 0] -- [ 0  1 0] here, at 120 deg
    ----------------------------------------------------------
    d_1+d_2: b = 1/3[-2 1 1 0] -- [-1 0 0] here, at 180 deg

All three are a-type, 3.180 A long, so the reaction lowers the elastic energy
(|b_1|^2+|b_2|^2 = 2|b|^2 against |b_1+b_2|^2 = |b|^2).

6_dislocations_8.py does not insert such a pair twice: when the dislocation
about to be inserted lands on a core already there, it takes the partner's
insertion back and puts in a single dislocation carrying b_1 + b_2 instead.
That shortcut is not used here. The point of this example is that the pair does
not have to be recognised and merged by hand -- the two insertions, each the
ordinary insertion of 6_dislocations_8.py, add up to the single dislocation by
themselves, provided two things are taken care of:

1. The cut. The lattice is torn along the cut of the dislocation being
   inserted, and `displace` traces that cut from the core along -b. Cut along
   their own Burgers vectors the pair tears the lattice along two planes 120
   deg apart and leaves a mess around the core, whatever the fields do. Both
   are therefore cut along the glide plane of the SUM, 180 deg
   (DislocationDef.glide_plane_b = [-1, 0, 0]): the elemental field of each is
   still the field of its own b -- beta_sigma() rotates every dislocation by
   its own Burgers vector -- but the frame of the insertion, and with it the
   cut, is laid along [-1 0 0]. The two cuts then coincide, as they do for the
   single dislocation the pair stands for.

2. The position. d_1 does not stay where it was put: inserting d_2 moves it,
   by about 2 A here. For the two to share a core in the END, d_2 has to be
   put where d_1 is going to land, which is only known after the insertion.
   The position is therefore solved for, by repeating the insertion of d_2
   until the core d_1 settles at and the core d_2 was put at are the same
   point: x_2^{k+1} = x_1(x_2^k), a fixed point of one insertion (see
   `solve_d2_position`). It converges in a few passes.

The result is compared against the dislocation it is supposed to reproduce:
the same lattice with a single 1/3[-2 1 1 0] dislocation inserted at the same
place, by the same code. See `compare` at the end of the output.

Run:
    PYTHONPATH=<repo>:<repo>/examples/article2026 python 2_dislocations_merge.py
"""
import pickle
from datetime import datetime

from dislocations import *
from glide_planes import clip_glide_plane, draw_glide_plane
import wurtzite as wzt
import numpy as np
import params

np.seterr(invalid="raise")

# INITIAL CONFIGURATION.
l0 = wzt.generate.create_lattice(
    dimensions=(19, 13, 1),  # (nx, ny, nz)
    cell="B4_GaN",
)

# PARAMETERS. The solver settings are those of 6_dislocations_8.py, so that
# this example says something about that algorithm and not about a different
# tuning of it.
n_points = 1000
n_iters = 20
method = "newton"
alpha = 1.0
tol = 1e-3

# Two dislocations sharing one core are one dislocation, so neither of them is
# pushed forward by the field of the other, Eq. (22), nor integrated through
# it, Eq. (29) -- the same exclusion that keeps a dislocation from feeling its
# own field, cf. dislocations._same_core_groups. The value is the distance [A]
# below which two cores count as one: a guard against floating-point noise in a
# configuration that is MEANT to be coincident, not a physical distance.
#
# Set it negative to recover the behaviour of the code before that rule, i.e.
# to let d_2 push d_1 forward by the field it has AT d_1. That is how the
# numbers quoted in `_same_core_groups` were measured, and it does not work:
# Eq. (29) wanders between 0.1 and 1.3 A over 20 iterations instead of
# converging, F_SigmaN does not settle (changes up to 7 after 50 passes), the
# search for the position of d_2 below cycles instead of closing
# (0.28 -> 2.23 -> 1.63 -> 0.62 -> 2.25 -> 1.70 A between the cores), and what
# comes out encircles 5.21 A at 158 deg with a 4-ring where the core should be.
coincident_tolerance = 1e-9

# The pair shares one core only if d_2 is put where d_1 is going to end up.
# `solve_d2_position` iterates x_2^{k+1} = x_1(x_2^k) until the two cores are
# closer than this [A], or until `max_position_passes` insertions have been
# spent. With the rule above d_1 does not move at all -- a dislocation does not
# displace itself -- so the first pass already lands on the fixed point and the
# loop is there to show that it does, and to find it if it does not.
position_tolerance = 1e-2
max_position_passes = 6

# Burgers vector of the two dislocations and of the dislocation they stand for.
# [1 0 0] is 1/3[2 -1 -1 0] and points along OX, [0 1 0] is 1/3[-1 2 -1 0] and
# points at 120 deg, so [-1 -1 0] is at 240 deg and [-1 0 0] at 180 deg.
B_1 = [-1, -1, 0]
B_2 = [0, 1, 0]
B_SUM = [-1, 0, 0]
# The glide plane both of them are cut along: that of the sum.
GLIDE_B = B_SUM

# Where d_1 goes in, and -- since a dislocation does not displace itself, and
# the pair is one dislocation -- where the merged core stays.
#
# The site is measured, by the criterion 6_dislocations_8.py uses for d_4: the
# dislocation of the sum, 1/3[-2 1 1 0], was inserted into the perfect lattice
# at each site of the grid x_c + i a_1/4 + j a_2/4, i, j = 0..3, over the
# middle of the crystal, and each core was read off the face of the bond graph
# that holds it. (19.875, 18.360) is the best of the sixteen: an 8-ring with
# the tee 0.50 A from its centre and nothing else out of place
# ({6: 54, 8: 1} within 14 A). The centre of the crystal itself,
# (19.875, 16.983), gives a 10-ring, and seven of the sites give a 4-ring.
D1_POSITION = [19.875, 18.360, 0.0]
_atoms_xy = np.asarray(l0.coordinates, dtype=float)[:, :2]

COLORS = ["brown", "#2a78d6", "#0b6b3a"]

# The cut is traced over a fixed distance in the frame of the insertion, so it
# has to reach past the crystal; cf. 6_dislocations_8.py.
_corners = np.asarray([[x, y]
                       for x in (_atoms_xy[:, 0].min(), _atoms_xy[:, 0].max())
                       for y in (_atoms_xy[:, 1].min(), _atoms_xy[:, 1].max())])
glide_plane_margin = 5.0 + float(
    np.linalg.norm(_corners - np.asarray(D1_POSITION, dtype=float)[:2],
                   axis=1).max())

# Figures.
fov_margin = 12.0
fig_width = 7.0
linewidth = 1.0
tee_scale = 0.5
gp_bond_tolerance = 0.77
gp_core_radius = 1.0
gp_style = dict(linewidth=1.75, lip_offset=0.157, head_length=0.665,
                head_angle=40.0, head_min_length=4.0, head_spacing=2.2,
                dash_length=0.7, dash_gap=0.4, head_dash_fraction=0.36)

xlim = (max(D1_POSITION[0] - fov_margin, _atoms_xy[:, 0].min()),
        min(D1_POSITION[0] + fov_margin, _atoms_xy[:, 0].max()))
ylim = (max(D1_POSITION[1] - fov_margin, _atoms_xy[:, 1].min()),
        min(D1_POSITION[1] + fov_margin, _atoms_xy[:, 1].max()))
figsize = (fig_width,
           fig_width * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]))

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename_prefix = f"2_dislocations_merge_{timestamp}"


def insert(lattice, present, d):
    """One insertion, exactly as 6_dislocations_8.py performs it."""
    log = displace(
        crystal=lattice, dislocations=present, d_n=d,
        n_iters=n_iters, n_points=n_points,
        glide_plane_margin=glide_plane_margin,
        method=method, alpha=alpha, tol=tol,
        coincident_tolerance=coincident_tolerance,
    )
    u = log.last_u_atoms
    new_lattice = wzt.generate.update_bonds(lattice.translate(u),
                                            tolerance=gp_bond_tolerance)
    return log, new_lattice


def core_of(d):
    return np.asarray(d.position, dtype=float)[:2]


def solve_d2_position(lattice_after_d1, d1_state, d1_core):
    """
    Finds the position d_2 has to be put at for the pair to share one core.

    Inserting d_2 moves d_1, so the core the pair ends up sharing is not known
    before the insertion: it is the fixed point of x_2 -> x_1(x_2), the
    position d_1 settles at when d_2 is inserted at x_2. The iteration starts
    from the core d_1 occupies before d_2 goes in, i.e. from the assumption
    that d_1 would not move at all, and is driven by the only thing that
    matters here -- the distance between the two cores after the insertion.

    Returns (position, log, lattice, passes), the last insertion being the one
    that met `position_tolerance`.
    """
    x2 = np.asarray(d1_core, dtype=float).copy()
    best = None
    for k in range(max_position_passes):
        d2 = wzt.model.DislocationDef(
            label="$d_2$", b=B_2, position=list(x2) + [0.0],
            plane=(0, 0, 1), color=COLORS[1], glide_plane_b=GLIDE_B)
        print(f"--- pass {k + 1}: d_2 at ({x2[0]:.4f}, {x2[1]:.4f})")
        log, lattice = insert(lattice_after_d1, d1_state, d2)
        ds = log.last_d_state.ds
        x1_new = core_of(ds[0])
        gap = float(np.linalg.norm(x1_new - x2))
        print(f"    d_1 settled at ({x1_new[0]:.4f}, {x1_new[1]:.4f}), "
              f"{gap:.4f} A from d_2")
        best = (x2.copy(), log, lattice, k + 1, gap)
        if gap < position_tolerance:
            print(f"    the two cores are the same point to "
                  f"{position_tolerance} A")
            break
        # x_2^{k+1} = x_1(x_2^k)
        x2 = x1_new
    return best


def burgers_of(lattice, d_state, dislocation_nr=None, radius=4.0,
               n_points=4000):
    """
    The Burgers vector the total distortion field encircles, i.e. the line
    integral of Eq. (23) taken along a circle of radius `radius` [A] about the
    core of dislocation `dislocation_nr` (about the mean of all cores if None).

    It is the measurement the whole example turns on: around a circuit that
    encloses both cores the field of the pair has to return b_1 + b_2, the
    Burgers vector of the single dislocation they stand for.
    """
    cores = np.stack([core_of(d) for d in d_state.ds])
    centre = cores.mean(axis=0) if dislocation_nr is None \
        else cores[dislocation_nr]
    t = np.linspace(0.0, 2.0 * np.pi, n_points)
    pts = centre.reshape(1, 2) + radius * np.stack([np.cos(t), np.sin(t)],
                                                   axis=1)
    dx = radius * np.stack([-np.sin(t), np.cos(t)], axis=1)
    betas = d2h(beta_sigma(points=h2d(pts), crystal=lattice, d_state=d_state))
    return np.trapezoid(np.einsum("nij,nj->ni", betas, dx), t, axis=0)


def ring_census(lattice, centre, radius=14.0, cutoff=1.93 + gp_bond_tolerance):
    """
    Sizes of the faces of the bond graph within `radius` of `centre`, as a
    histogram. A perfect wurtzite lattice seen along [0001] is all 6-rings; an
    a-type core shows up as a single 8-ring, so the census says whether what is
    left around the merged core is ONE core or two.
    """
    xy = np.asarray(lattice.coordinates, dtype=float)[:, :2]
    sp = np.asarray(lattice.atomic_number)
    sel = np.flatnonzero(np.linalg.norm(xy - np.asarray(centre).reshape(1, 2),
                                        axis=1) < radius)
    xy, sp = xy[sel], sp[sel]
    n = len(xy)
    d = np.linalg.norm(xy[:, None, :] - xy[None], axis=2)
    d = np.where(sp[:, None] != sp[None, :], d, np.inf)
    nbrs = [np.flatnonzero((d[i] < cutoff) & (d[i] > 1e-9)) for i in range(n)]
    order = []
    for i in range(n):
        a = np.arctan2(xy[nbrs[i], 1] - xy[i, 1], xy[nbrs[i], 0] - xy[i, 0])
        order.append(list(np.asarray(nbrs[i])[np.argsort(a)]))
    seen, faces = set(), []
    for u in range(n):
        for v in order[u]:
            if (u, v) in seen:
                continue
            face, a, b = [], u, v
            while True:
                seen.add((a, b))
                face.append(a)
                ring = order[b]
                a, b = b, ring[(ring.index(a) - 1) % len(ring)]
                if (a, b) in seen:
                    break
            faces.append(face)
    sizes = {}
    for f in faces:
        if len(f) < 12:  # the outer face of the selection is not a ring
            sizes[len(f)] = sizes.get(len(f), 0) + 1
    return dict(sorted(sizes.items()))


def draw(lattice, ds, planes, cores, filename):
    fig, ax = wzt.visualization.plot_atoms_2d(lattice, xlim=xlim, ylim=ylim,
                                              figsize=figsize)
    for d in ds:
        wzt.visualization.display_tee_2d(ax, d, scale=tee_scale)
    for k, (d, plane) in enumerate(zip(ds, planes)):
        for piece in clip_glide_plane(plane, lattice.coordinates, cores,
                                      core_radius=gp_core_radius,
                                      bbox=(xlim, ylim)):
            draw_glide_plane(ax, piece, b=d.b,
                             half_plane=getattr(d, "half_plane", None),
                             color=d.color, dashed=(k != len(ds) - 1),
                             alpha=1.0 if k == len(ds) - 1 else 0.5,
                             **gp_style)
    for extension in ("pdf", "svg"):
        fig.savefig(f"{filename}.{extension}", bbox_inches="tight")
    return fig


def main(parameters):
    is_save_state = not parameters.get("skip_save_state")
    print(f"d_1 goes in at ({D1_POSITION[0]:.3f}, {D1_POSITION[1]:.3f})")
    print(f"Cut traced over {glide_plane_margin:.1f} A from each core")

    # --- d_1 alone -------------------------------------------------------
    d1 = wzt.model.DislocationDef(
        label="$d_1$", b=B_1, position=list(D1_POSITION), plane=(0, 0, 1),
        color=COLORS[0], glide_plane_b=GLIDE_B)
    print("=== inserting d_1 (240 deg), cut along the 180 deg glide plane")
    log1, l1 = insert(l0, [], d1)
    ds1 = log1.last_d_state.ds
    plane1 = log1.last_glide_planes_displaced[-1]
    b1 = burgers_of(l1, log1.last_d_state, dislocation_nr=0)
    print(f"    b_1 encircled: ({b1[0]:.4f}, {b1[1]:.4f}), "
          f"|b| = {np.linalg.norm(b1):.4f} A, "
          f"{np.degrees(np.arctan2(b1[1], b1[0])) % 360:.2f} deg")

    # --- d_2 into the same core ------------------------------------------
    print("=== inserting d_2 (120 deg) into the core of d_1")
    x2, log2, l2, passes, gap = solve_d2_position(l1, ds1, core_of(ds1[0]))
    ds2 = log2.last_d_state.ds
    cores = [core_of(d) for d in ds2]
    b_pair = burgers_of(l2, log2.last_d_state, radius=6.0)
    print(f"    cores after {passes} pass(es): "
          + ", ".join(f"({c[0]:.4f}, {c[1]:.4f})" for c in cores)
          + f"; {gap:.2e} A apart")
    print(f"    b encircled around the pair: "
          f"({b_pair[0]:.4f}, {b_pair[1]:.4f}), "
          f"|b| = {np.linalg.norm(b_pair):.4f} A, "
          f"{np.degrees(np.arctan2(b_pair[1], b_pair[0])) % 360:.2f} deg")
    print(f"    rings around the merged core: "
          f"{ring_census(l2, np.mean(cores, axis=0))}")

    # --- the dislocation the pair stands for -----------------------------
    print("=== inserting 1/3[-2 1 1 0] (180 deg) alone, at the same place")
    d_single = wzt.model.DislocationDef(
        label="$d$", b=B_SUM, position=list(np.mean(cores, axis=0)) + [0.0],
        plane=(0, 0, 1), color=COLORS[2])
    log_s, l_s = insert(l0, [], d_single)
    ds_s = log_s.last_d_state.ds
    b_s = burgers_of(l_s, log_s.last_d_state, radius=6.0)
    print(f"    b encircled: ({b_s[0]:.4f}, {b_s[1]:.4f}), "
          f"|b| = {np.linalg.norm(b_s):.4f} A, "
          f"{np.degrees(np.arctan2(b_s[1], b_s[0])) % 360:.2f} deg")
    print(f"    rings around its core: "
          f"{ring_census(l_s, core_of(ds_s[0]))}")

    # --- the comparison --------------------------------------------------
    # The two lattices are the same configuration only up to a rigid
    # translation: the displacement field is fixed by u(x_o) = 0 at a point
    # half a Burgers vector from the core, and the pair carries the x_o of each
    # of its two insertions.
    a = np.asarray(l2.coordinates, dtype=float)
    b = np.asarray(l_s.coordinates, dtype=float)
    shift = (b - a).mean(axis=0)
    diff = np.linalg.norm((a + shift) - b, axis=1)
    print("=== compare: pair against the single dislocation")
    print(f"    rigid shift removed: ({shift[0]:.4f}, {shift[1]:.4f}) A")
    print(f"    atom positions: mean {diff.mean():.4f} A, "
          f"max {diff.max():.4f} A")

    draw(l1, ds1, [plane1], [core_of(ds1[0])],
         f"{filename_prefix}_1_d1")
    draw(l2, ds2, log2.last_glide_planes_displaced, cores,
         f"{filename_prefix}_2_pair")
    draw(l_s, ds_s, log_s.last_glide_planes_displaced, [core_of(ds_s[0])],
         f"{filename_prefix}_3_single")

    if is_save_state:
        with open(f"state_merge_{timestamp}.pkl", "wb") as f:
            pickle.dump({
                "l": [l1, l2, l_s],
                "dislocations": [ds1, ds2, ds_s],
                "glide_planes": [[plane1],
                                 list(log2.last_glide_planes_displaced),
                                 list(log_s.last_glide_planes_displaced)],
                "convergence": [log1.convergence, log2.convergence,
                                log_s.convergence],
                "d2_position": x2,
                "colors": COLORS,
            }, f)


if __name__ == "__main__":
    main(params.read_default_params())
