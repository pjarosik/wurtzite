import pickle
from datetime import datetime

from dislocations import *
from glide_planes import (clip_glide_plane, draw_glide_plane,
                          snap_to_bond_midpoints)
import wurtzite as wzt
import math
from pathlib import Path
import numpy as np
import params

np.seterr(invalid="raise")

# INITIAL CONFIGURATION CONFIGURATION.
l0 = wzt.generate.create_lattice(
    dimensions=(19, 13, 1),  # (nx, ny, nz)
    cell="B4_GaN",
)

# PARAMETERS.
# Number of integration points.
n_points = 1000
# Maximum number of iterations of the scheme solving Eq. (29).
n_iters = 20
# Method used to solve Eq. (29) for the positions of the dislocations already
# inserted into the lattice:
# - "newton": the modified Newton-Raphson scheme, Eqs. (30)-(33),
# - "picard": successive substitution.
method = "newton"
# Relaxation (multiplicity) factor of the Newton-Raphson corrections.
# alpha = 1.0 is the classical Newton-Raphson scheme; alpha < 1 turns it into
# the modified (relaxed) one. The residual contracts with the ratio (1 - alpha),
# so the classical scheme needs 2-4 iterations here instead of the 7-9 needed
# at alpha = 0.6, and all the values tried (0.6, 0.8, 1.0) converge to the same
# configuration (cores to 1.3e-3 A, atoms to 5.3e-4 A).
alpha = 1.0
# Convergence criterion [A]: stop as soon as max_d ||Delta x_d|| < tol.
tol = 1e-3
# How close two cores have to be [A] before the dislocation about to be
# inserted is taken to sit ON one already inserted, and the two are merged into
# a single dislocation instead (see the loop in `main`). The merge is only
# justified when the cores are the same point, so this is a guard against
# floating-point noise and not a physical distance.
coincident_core_tolerance = 1e-6

# Display parameters
# If True, the current configuration will be displayed after each dislocation
# is inserted.
# Otherwise, the current dislocation is only saved to the {name}_{timestamp}.svg
# file.
show_img = True
# Field of view: the OX/OY limits are derived from the bounding box of the
# dislocation cores (see `xlim`/`ylim` below), so that the figures show the
# neighbourhood of the dislocations instead of the whole -- mostly undistorted
# -- crystal. `fov_margin` is the margin left around the outermost cores [A].
fov_margin = 5.0
# Width of the figure [inches]; the height is derived from the field of view,
# so that the aspect ratio of the figure matches the aspect ratio of the data
# (plot_atoms_2d draws with aspect="equal").
fig_width = 12.0
# Size of every piece of lettering in the figure [points]: the axis labels, the
# tick labels and the labels of the tees.
#
# The figure is 12 in wide and is included in the paper at 0.49\textwidth, i.e.
# at 181.6 bp, so what is drawn here is reduced by about 1:4.4 on the page --
# the exact ratio depends on the lettering itself, because the saved page is
# cropped to the content (bbox_inches="tight"). 44 pt comes out as 10.1 bp on
# the page, which is the body size of the paper (sn-jnl sets \normalsize to
# 10 bp). Change `fig_width` or the fraction of \textwidth the figure is
# included at and this has to be rescaled in proportion.
font_size = 44
# Distance [A] from a core at which its label is written. At the size above the
# label no longer fits in the gap just below the core, so it is put on the side
# the extra half-plane does NOT point to (see `tee_label_offset`), where it
# clears both the bar and the stem of the tee whatever the orientation.
tee_label_distance = 2.3
# Glide plane line width [points]
linewidth = 1.225
# Colour of a glide plane whose dislocation does not define one.
gp_color = "tab:blue"
# Size of the dislocation tees (the inverted-T symbols).
tee_scale = 0.6
# The glide plane is drawn as a pair of opposed harpoons (like the LaTeX
# \rightleftharpoons), one per lip of the cut, showing the direction in which
# each lip slips. `gp_lip_offset` [A] is the distance of each harpoon from the
# traced cut -- it stays well inside the interplanar gap (~1.84 A), so the two
# harpoons remain between the same pair of atomic planes as the cut itself.
# Each glide plane is drawn in the colour of its own dislocation, i.e. in the
# colour of its tee (see the `color` field of the definitions below).
gp_lip_offset = 0.157
# Length [A] and half-angle [deg] of the barb of a harpoon head. On a SOLID
# glide plane the barb is kept short on purpose: it must not reach the
# neighbouring head of the OTHER lip, which points the opposite way and grows
# towards it, or the two fuse into a single chevron reading as one arrowhead
# across both lines. The condition is
# 2 * gp_head_length * cos(gp_head_angle) < gp_head_spacing / 2, and
# draw_glide_plane() enforces it. On a dashed glide plane the heads sit at
# opposite ends of a dash and cannot meet.
gp_head_length = 0.665
gp_head_angle = 40.0
# A harpoon head is only drawn on pieces of the glide plane at least this long
# [A]; shorter pieces are drawn as plain lines.
gp_head_min_length = 4.0
# Distance [A] between consecutive harpoon heads on one lip, so that the
# direction of the slip can be read anywhere along a glide plane and not only
# where it ends. The two lips take alternate stations, i.e. a head of one falls
# half of this distance from the heads of the other.
gp_head_spacing = 2.2
# The glide planes of the dislocations inserted EARLIER are drawn dashed and
# half transparent, so that the one belonging to the dislocation inserted in
# the panel at hand -- solid and opaque -- can be told from those that are only
# being carried along.
#
# The dashes are laid out in the plane of the figure, in Angstroem, and each
# dash carries exactly one harpoon head, at the end its lip slips towards. A
# dash and the one facing it on the other lip therefore read as a single
# \rightleftharpoons. `gp_dash_length` is thus the length of one harpoon, and
# the barb is kept to `gp_head_dash_fraction` of it, so that the two stay in
# proportion however often the harpoons are made to repeat.
gp_previous_alpha = 0.5
gp_dash_length = 0.7
gp_dash_gap = 0.4
gp_head_dash_fraction = 0.36
# If True, every panel shows the glide planes of ALL the dislocations inserted
# so far, not only the one inserted last. The glide planes of the earlier
# dislocations are carried through the displacement field of every subsequent
# insertion, so the steps left on them by the later cuts are visible.
gp_show_previous = True
# The parameters above, in the form draw_glide_plane() takes them. They are
# passed explicitly at every call: glide_planes.py carries its own defaults,
# and they must not silently override what is set here.
gp_style = dict(linewidth=linewidth, lip_offset=gp_lip_offset,
                head_length=gp_head_length, head_angle=gp_head_angle,
                head_min_length=gp_head_min_length,
                head_spacing=gp_head_spacing,
                dash_length=gp_dash_length, dash_gap=gp_dash_gap,
                head_dash_fraction=gp_head_dash_fraction)
# The glide plane is not drawn closer than this [A] to any dislocation core:
# there the two lips of the cut merge and a single line stops representing the
# cut at all (see clip_glide_plane). About half a Ga-N bond, so the line stops
# just clear of the core atoms. This used to be 4.0 A, to hide the staircase
# that displace_glide_plane() produced before it was made to weight the atom
# displacements smoothly; measured against the current curves the polyline is
# as smooth at 0.5 A from a core (turn <= 0.39 deg per 0.1 A step) as it is in
# the bulk, so the exclusion is now a statement about the physics only.
gp_core_radius = 1.0
# Which line stands for a glide plane in the figures. There are two, and the
# choice is made per dislocation, by `glide_plane_line` in its definition
# below; `gp_line_default` is what a dislocation that does not state one gets.
#
#   "traced"    -- the cut as the ODE of Eq. (29) traces it. It is the cut the
#                  lattice was actually torn along, so it is what the figure
#                  should show wherever it can be shown: it carries the
#                  curvature the total distortion field gives the cut.
#   "midpoints" -- the polyline through the midpoints of the bonds that cut
#                  crosses (see snap_to_bond_midpoints). Those midpoints lie
#                  on the cut surface by construction, so the line cannot run
#                  into an atom; what it gives up is that it no longer follows
#                  Eq. (29), only the bonds Eq. (29) picked out. A device for
#                  the figures, not a statement about the cut.
#
# d_4 and d_5 are drawn through the midpoints. Their traced cuts pass closest
# to the atoms of all six (0.645 and 0.569 A, against 0.67-0.79 A for the
# rest), close enough that the line reads as if it went through a row rather
# than between two; drawn through the midpoints they keep 0.89 and 0.75 A,
# against the 0.918 A of a cut exactly half way between two rows.
gp_line_default = "traced"
# `gp_bond_tolerance` must be the tolerance the bonds in the figure are drawn
# with, so that the line is snapped to the bonds the reader actually sees.
# `gp_midpoint_core_radius` [A] drops the midpoints that lie closer than this
# to a core. It used to be 2.0, to hide the chords that cut the corner around
# a core; now that snap_to_bond_midpoints rounds those corners it is simply
# the radius the clipping already keeps the line out of, so the line reaches
# as far towards each core as the traced one does.
gp_bond_tolerance = 0.77
gp_midpoint_core_radius = gp_core_radius
# The midpoints stop at the last bond the cut crosses, which is short of where
# the clipping decided the line should end -- by up to a bond length in the
# bulk, and by more at the border of the crystal, where the last rows are no
# longer bonded across the cut. `gp_midpoint_extension` [A] is how far an end
# of a piece may be carried out along the traced cut to reach that end.
gp_midpoint_extension = 3.0
# Pieces shorter than this [A] are not drawn, whichever line is chosen: they
# are the stubs the clipping leaves at the border of the figure (0.4-0.7 A,
# i.e. a single dash), too short to read as a cut and easy to mistake for a
# mark on the lattice.
gp_min_length = 1.5

# offset_0: The offset that will be added to the position of each
# dislocation.
# The purpose of the offset was to move all the dislocations to satisfy
# requirements for the figures generated in the target article,
# i.e. two unit cells margin at the top, etc.
ny = 2
ox = l0.cell.dimensions[1] * 0.5
oy = l0.cell.dimensions[1] * math.sqrt(3) / 2
offset_0 = np.asarray([2 * l0.cell.dimensions[0] + ox, oy, 0])

# The two in-plane lattice vectors in Cartesian coordinates [A]: a_1 along OX,
# a_2 at 120 deg to it, both of length a = 3.180 A. They are how a core is moved
# by whole unit cells, and how the orientation of a Burgers vector is read: a
# Miller [u v 0] is u a_1 + v a_2, so [1 1 0] points at 60 deg and [0 -1 0] at
# -60 deg, i.e. along the 120 deg line.
_a1 = np.asarray(l0.cell.to_cartesian_indices(np.asarray([1, 0, 0])), dtype=float)
_a2 = np.asarray(l0.cell.to_cartesian_indices(np.asarray([0, 1, 0])), dtype=float)

# Everything matplotlib writes by itself -- the axis labels and the tick labels
# -- at the size set above. The labels of the tees are passed `font_size`
# explicitly, display_tee_2d does not read the rc.
plt.rcParams.update({
    "font.size": font_size,
    "axes.labelsize": font_size,
    "xtick.labelsize": font_size,
    "ytick.labelsize": font_size,
})


def tee_label_offset(d):
    """Where to write the label of `d`, in units of `tee_scale` (which is how
    display_tee_2d takes it): `tee_label_distance` from the core, on the side
    opposite to the extra half-plane."""
    half_plane = getattr(d, "half_plane", None)
    if half_plane is None:
        return (0.0, -tee_label_distance / tee_scale)
    u = np.asarray(half_plane, dtype=float)[:2]
    u = u / np.linalg.norm(u)
    return tuple(-u * tee_label_distance / tee_scale)


# Filename prefix (will be prepended to all filenames generated by this script).
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename_prefix = f"6_dislocations_{timestamp}"

# One colour per dislocation, used for its tee AND for its glide plane, so that
# a line can be traced back to the dislocation it belongs to. Slots 2-6 are the
# categorical palette of the convergence plot, in the same order, so that a
# dislocation wears the same colour in both figures -- plot_convergence.py reads
# this list back from the state file. d_1 is brown: it carries no convergence
# history (there is nothing to solve for when it is inserted into the perfect
# lattice), so it never appears in the convergence plot and does not take one of
# its slots.
DISLOCATION_COLORS = [
    "brown",    # d_1
    "#2a78d6",  # d_2 -- blue
    "#0b6b3a",  # d_3 -- dark green
    "#1baf7a",  # d_4 -- aqua
    "#e87ba4",  # d_5 -- magenta
    "#8a63d2",  # d_6 -- violet
]

dislocations = [
    wzt.model.DislocationDef(
        # dislocation label (only for the presentation purpose)
        label="$d_1$",
        # Burger's vector
        b=[1, 0, 0],
        # dislocation core position
        position=[3.190 + 0.8 + 6 * l0.cell.dimensions[0], 10, 7.5] + offset_0,
        # dislocation plane
        plane=(0, 0, 1),
        # dislocation tee color (only for the presentation purpose)
        color=DISLOCATION_COLORS[0]
    ),
    wzt.model.DislocationDef(
        label="$d_2$",
        b=[1, 0, 0],
        position=[2.35, 9.66, 0] + offset_0,
        plane=(0, 0, 1),
        color=DISLOCATION_COLORS[1]
    ),
    wzt.model.DislocationDef(
        label="$d_3$",
        b=[0, 1, 0],
        position=[8.53, 17.61, 0] + offset_0,
        plane=(0, 0, 1),
        color=DISLOCATION_COLORS[2]
    ),
    # d_4 carries 1/3[1 1 -2 0], i.e. [1 1 0] in the three-index notation used
    # here, so its Burgers vector points at 60 deg and not along OX as in the
    # earlier version of this example. A cut is traced from the core along -b,
    # so d_4's cut runs DOWN and to the left, at 240 deg. Everything else about
    # the configuration -- the other five cores and their Burgers vectors -- is
    # as it was.
    #
    # The site follows the direction of b and was measured, not guessed. The
    # site the old [1 0 0] dislocation occupied, (2.82, 21.54), is wrong for
    # [1 1 0]: the core comes out as a 6-ring with a 4-ring beside it, with the
    # tee 1.25 A from the centre of that ring, where every other core here is
    # an 8-ring with the tee 0.45-0.72 A from its centre.
    #
    # [1 1 0] was therefore inserted into the d_1 ... d_3 configuration at a
    # grid of sites covering one unit cell, (2.82, 21.54) + i a_1/4 + j a_2/4,
    # and each core was measured by the face of the bond graph that holds it.
    # (1.627, 23.605) is the clear winner: an 8-ring with the tee 0.40 A from
    # its centre, the best of any core in this example, and d_1, d_2 and d_3
    # keep their 8-rings. The other sites give 4-, 6-, 10- and 12-rings, or a
    # tee 0.84-1.57 A off the centre; two of them tear the lattice apart.
    #
    # Why a shift is needed at all: the lattice around a fresh core slides by
    # about -b/2 -- `x_o` in `dislocations` puts the reference point of the
    # Love solution at +b/2 -- so the ring that forms around the core is not
    # the ring that was there before the insertion.
    #
    # Moving d_4 a further -0.20 A across its cut, the way d_5 below is moved,
    # was tried and rejected: it takes the clearance of the cut the wrong way,
    # 0.644 -> 0.425 A, although the rigid-shift estimate promised 0.844 A.
    # The estimate only holds while the core stays put; d_4 relocates far
    # enough that the lattice around it re-relaxes and the estimate breaks.
    # The site below is therefore the one chosen on the ring criterion, and its
    # cut clears the atoms by 0.644 A, which is in line with the other five.
    wzt.model.DislocationDef(
        label="$d_4$",
        # Drawn through the bond midpoints, not along the traced cut: see
        # `gp_line_default` above.
        glide_plane_line="midpoints",
        b=[1, 1, 0],
        position=[1.627, 23.605, 0],
        plane=(0, 0, 1),
        color=DISLOCATION_COLORS[3]
    ),
    # d_5 is shifted by (-0.349, +0.195) A from the (18.57, 18.92) it used to
    # sit at. That is a shift ACROSS its own cut, and it is there so that the
    # cut runs down the middle of the gap between two atomic rows instead of
    # along one of them. The rows leave a 1.836 A channel (the spacing across
    # a <1 1 0> direction alternates 1.836 and 0.918 A), so a cut centred in
    # the channel clears the atoms by 0.918 A; at the old site d_5's cut came
    # within 0.334 A of them -- it was drawn THROUGH the row, while every
    # other cut here keeps 0.57-0.82 A. Here it keeps 0.569 A, and the tee
    # also ends up better centred in its ring (0.33 A from the centre, against
    # 0.64 A before).
    #
    # The shift was measured on the finished configuration, not predicted from
    # the undeformed lattice: the core travels about 3.1 A between the position
    # it is defined at and the position it settles at, so the clearance of the
    # cut has to be read off where the cut actually ends up. The drawn polyline
    # was translated across its own normal and the clearance remeasured against
    # the real atoms; the optimum is a single sharp peak at -0.40 A. Candidate
    # sites taken from the undeformed lattice instead (the site + i a_1/4 +
    # j a_2/4 grid that worked for d_4) all failed: they either left the
    # clearance at 0.30-0.35 A or turned the core into a 12-ring.
    wzt.model.DislocationDef(
        label="$d_5$",
        # Drawn through the bond midpoints, not along the traced cut: see
        # `gp_line_default` above.
        glide_plane_line="midpoints",
        b=[1, 1, 0],
        position=[18.221, 19.115, 0] + offset_0,
        plane=(0, 0, 1),
        color=DISLOCATION_COLORS[4]
    ),
    wzt.model.DislocationDef(
        label="$d_6$",
        b=[0, -1, 0],
        position=[14.01, 4.74, 0] + offset_0,
        plane=(0, 0, 1),
        color=DISLOCATION_COLORS[5]
    )
]
# How many of the dislocations above are actually inserted. Set to 4 to stop
# after d_4 and look at what the four give, instead of waiting for d_5 and
# d_6; the field of view and the length of the cuts below follow from the
# dislocations that are inserted, so they adapt. Set to len(dislocations) for
# the whole configuration.
n_dislocations = len(dislocations)
dislocations = dislocations[:n_dislocations]
# How far the cut is traced from the core [A]. `get_glide_plane` integrates the
# ODE over t_span = (0, -glide_plane_margin) in the local frame of the
# dislocation, so this is a hard end to the curve: with the default 35 the cut
# ended a few A inside the crystal, and both the drawn line and the tear in the
# lattice stopped there in mid-air.
#
# It is not only a drawing matter. The curve is what
# get_integration_path_via_energy splits the lattice graph along; an atom whose
# x falls outside the traced range gets its side from a straight line through
# the core instead. So the cut has to reach past the crystal, and the value is
# derived rather than guessed: the distance from the farthest core to the
# farthest corner of the crystal, plus a margin. clip_glide_plane trims
# whatever overshoots the atoms when drawing.
_atoms_xy = np.asarray(l0.coordinates, dtype=float)[:, :2]
_corners = np.asarray([[x, y]
                       for x in (_atoms_xy[:, 0].min(), _atoms_xy[:, 0].max())
                       for y in (_atoms_xy[:, 1].min(), _atoms_xy[:, 1].max())])
glide_plane_margin = 5.0 + max(
    np.linalg.norm(_corners - np.asarray(d.position, dtype=float)[:2], axis=1).max()
    for d in dislocations)
print(f"Glide plane traced over {glide_plane_margin:.1f} A from each core")

# Numbers of the dislocations for which the (interactive, and quite expensive)
# diagnostic plots of the beta field and the glide planes should be displayed,
# e.g. {5}. Empty set = batch run.
debug_plots = set()

# Field of view: the bounding box of the dislocation cores, extended by
# `fov_margin` and clipped to the extent of the crystal (so that no vacuum is
# shown around the lattice).
_cores = np.stack([np.asarray(d.position, dtype=float) for d in dislocations])
_atoms = np.asarray(l0.coordinates, dtype=float)
xlim = (max(_cores[:, 0].min() - fov_margin, _atoms[:, 0].min()),
        min(_cores[:, 0].max() + fov_margin, _atoms[:, 0].max()))
ylim = (max(_cores[:, 1].min() - fov_margin, _atoms[:, 1].min()),
        min(_cores[:, 1].max() + fov_margin, _atoms[:, 1].max()))
# Keep the figure aspect ratio equal to the aspect ratio of the field of view.
figsize = (fig_width,
           fig_width * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]))
print(f"Field of view: xlim={xlim}, ylim={ylim}, figsize={figsize}")



def main(params):
    current_state = params.get("init_state")
    start_dislocation = params.get("start_dislocation")
    is_save_state = not params.get("skip_save_state")

    if not current_state:
        # We start from the perfect configuration
        l = l0  # Current lattice
        current_dislocations = []  # Dislocations already applied
        n_ready_dislocations = 0
    else:
        # Start from the state read from the .pkl file
        l = current_state["l"][start_dislocation]  # Current lattice
        # Dislocations already applied
        current_dislocations = current_state["dislocations"][start_dislocation]
        # Number of dislocations already applied. For example, if already
        n_ready_dislocations = len(current_dislocations)

    ls = []
    all_dislocation_states = []
    all_convergence = []
    all_glide_planes = []
    # The glide planes of the dislocations inserted so far, in the coordinate
    # system of the figures, one polyline per dislocation. They are carried
    # through the displacement field of every subsequent insertion (see below),
    # so they keep the steps left on them by the cuts made in the meantime.
    carried_planes = []
    # The configuration as it was BEFORE each insertion of this run, so that an
    # insertion can be taken back; one entry per insertion, in order.
    snapshots = []

    for i in range(n_ready_dislocations, len(dislocations)):
        d = dislocations[i]
        print(f"------------------------------------------ DISLOCATION: {i+1}")

        # Two dislocations sharing one core are ONE dislocation whose Burgers
        # vector is the sum of theirs. CoincidentDislocations.mac proves it on
        # the elemental field: beta_theta = cos(theta) M_x + sin(theta) M_y for
        # any theta, so the field depends on a dislocation only through the
        # VECTOR b, superposition of coincident fields is the field of the
        # vector sum, and the circuit integral of the sum returns that sum.
        #
        # Inserting the second one as a separate dislocation does not work: its
        # partner then lies exactly on its cut, where the displacement jumps by
        # b, and Eq. (29) has no side to integrate from there -- in the
        # six-dislocation example it threw the lattice apart. So the pair is
        # not inserted twice. The insertion of the partner is taken back, the
        # configuration returns to what it was before it, and the single merged
        # dislocation goes in instead. (The six dislocations defined above have
        # six distinct cores, so nothing below is exercised by this run; it is
        # kept for the coincident-pair variant of the example.)
        #
        # The lattice, the dislocations and the glide planes are rolled back,
        # but the RECORD of the insertion that was taken back is kept: its
        # figure, its convergence history and its state stay in the lists
        # below, so that the two can be compared side by side -- the panel of
        # d_4 alone and the panel of d_4 + d_5 inserted into the very same
        # configuration. The figures are numbered by `len(ls)`, so the merged
        # insertion simply takes the next panel number instead of overwriting
        # the one taken back. The state file therefore holds one entry that is
        # a dead end of the chain (it is not the configuration the next
        # insertion starts from); `snapshots` is the chain bookkeeping and IS
        # truncated, so that a later merge still finds the right snapshot.
        merged_with = None
        for j, dj in enumerate(current_dislocations):
            dist = np.linalg.norm(np.asarray(dj.position, dtype=float)[:2]
                                  - np.asarray(d.position, dtype=float)[:2])
            if dist < coincident_core_tolerance:
                merged_with = j
                break
        if merged_with is not None:
            k = merged_with - n_ready_dislocations
            if k < 0:
                print(f"  {d.label} shares the core of "
                      f"{current_dislocations[merged_with].label}, which came "
                      f"from the state file -- its insertion cannot be taken "
                      f"back, so the two are left separate.")
            else:
                partner = dislocations[merged_with]
                # The core AFTER the partner was inserted, which is where the
                # merged dislocation belongs. (A dislocation does not move at
                # its own insertion, so this is also where it was put.)
                core = np.asarray(current_dislocations[merged_with].position,
                                  dtype=float)
                b_sum = [int(v) for v in (np.asarray(partner.b, dtype=int)
                                          + np.asarray(d.b, dtype=int))]
                label = f"{partner.label.rstrip('$')}+{d.label.lstrip('$')}"
                print(f"  {d.label} sits on the core of {partner.label} "
                      f"({dist:.1e} A apart): taking back the insertion of "
                      f"{partner.label} and inserting {label} with "
                      f"b = {b_sum} instead.")
                snap = snapshots[k]
                l = snap["l"]
                current_dislocations = snap["ds"]
                carried_planes = list(snap["planes"])
                del snapshots[k:]
                d = wzt.model.DislocationDef(
                    label=label, b=b_sum, position=list(core),
                    plane=d.plane, color=d.color)

        snapshots.append({"l": l, "ds": current_dislocations,
                          "planes": list(carried_planes)})
        # Calculate displacement + auxiliary information
        log = displace(
            crystal=l,
            dislocations=current_dislocations,
            d_n=d,
            n_iters=n_iters,
            n_points=n_points,
            glide_plane_margin=glide_plane_margin,
            method=method,
            alpha=alpha,
            tol=tol,
            plot_local=(i in debug_plots),
            plot_local_planes=(i in debug_plots)
        )
        all_convergence.append(log.convergence)
        # Displacement.
        u = log.last_u_atoms
        # Log of the last state
        # (where dislocations are located, glide planes, etc.)
        last_d_state = log.last_d_state
        current_dislocations = last_d_state.ds
        # The configuration the glide planes of the earlier dislocations are
        # still expressed in.
        l_before = l
        # Translate current lattice according to the displace.
        l = l.translate(u)
        # Update bonds between atoms. The tolerance is added to the sum of the
        # covalent radii (1.93 A for Ga-N), so a bond is drawn up to
        # 1.93 + tolerance.
        #
        # It used to be 0.55, i.e. 2.48 A, and that cut the lattice where it is
        # strained: where the cuts of the last dislocations run, the bonds
        # stretch past 2.48 A, so they vanished from the figure and left atoms
        # hanging with two bonds, as if the crystal had holes in it.
        #
        # 0.77, i.e. 2.70 A, draws all of them. It is chosen from the spectrum
        # of interatomic distances, which has a clean gap around it in every
        # panel: in the last one the stretched bonds that must be drawn end at
        # 2.608 A and the closest pair that must NOT be bonded is 2.783 A
        # apart, so the whole window 2.61-2.78 A gives the same figure (the
        # earlier panels leave even more room: 2.57 against 2.94).
        #
        # What stays unbonded at 2.70 A is one atom per dislocation, with its
        # nearest free partner 2.78 A away or more: the dangling bond where the
        # extra half-plane ends, i.e. the core itself.
        l = wzt.generate.update_bonds(l, tolerance=gp_bond_tolerance)
        # Draw atoms.
        fig, ax = wzt.visualization.plot_atoms_2d(l, xlim=xlim, ylim=ylim, figsize=figsize)
        # Draw tees.
        for d in current_dislocations:
            wzt.visualization.display_tee_2d(ax, d, scale=tee_scale,
                                             fontsize=font_size,
                                             label_offset=tee_label_offset(d))

        # The glide planes carried into the configuration that is actually
        # drawn (i.e. after the current dislocation has been inserted). The
        # plane of the dislocation inserted now comes from `displace`, which
        # traced it in the configuration deformed by the earlier dislocations
        # and then carried it through its own displacement field. The planes of
        # the earlier dislocations are carried through that same field here --
        # they are material surfaces, so the cut made now tears them, and the
        # step this leaves is exactly what shows that the glide plane of, say,
        # d_1 has itself been dislocated by d_3.
        # The cut that the dislocation inserted now makes in the lattice, traced
        # in the configuration the earlier glide planes are still expressed in.
        # It is what tears them, so it has to be kept out of the averaging --
        # otherwise the step it leaves is smeared over ~2 A and reads as a bend.
        new_cut = log.last_glide_planes[-1]
        carried_planes = [
            displace_glide_plane(g, atoms_local=l_before.coordinates, u_atoms=u,
                                 other_cuts=[new_cut])
            for g in carried_planes
        ]
        carried_planes.append(log.last_glide_planes_displaced[-1])

        cores = [d.position for d in current_dislocations]
        drawn = list(zip(current_dislocations, carried_planes))
        if not gp_show_previous:
            drawn = drawn[-1:]
        segments_per_dislocation = []
        for k, (d, plane) in enumerate(drawn):
            segments = clip_glide_plane(plane, l.coordinates, cores,
                                        core_radius=gp_core_radius,
                                        bbox=(xlim, ylim))
            if (d.glide_plane_line or gp_line_default) == "midpoints":
                # Redraw each piece through the midpoints of the bonds it
                # crosses. Those midpoints lie on the cut surface, so the line
                # ends up between the two atomic rows by construction instead
                # of wherever the traced curve of Eq. (29) happened to drift
                # to. Drawing only -- no atom is touched.
                # A piece may come back as several: the midpoints are dropped
                # inside a core ring, and what is left on either side is a
                # piece of its own.
                segments = [out
                            for s in segments
                            for out in snap_to_bond_midpoints(
                                s, l.coordinates, l.atomic_number, cores,
                                bond_cutoff=1.93 + gp_bond_tolerance,
                                core_radius=gp_midpoint_core_radius,
                                max_extension=gp_midpoint_extension,
                                min_length=gp_min_length)]
            else:
                segments = [s for s in segments
                            if np.linalg.norm(np.diff(np.asarray(s)[:, :2],
                                                      axis=0),
                                              axis=1).sum() >= gp_min_length]
            segments_per_dislocation.append(segments)
            # d_1 ... d_{i-1} dashed, d_i solid.
            is_last = (k == len(drawn) - 1)
            for p in segments:
                draw_glide_plane(ax, p, b=d.b,
                                 half_plane=getattr(d, "half_plane", None),
                                 color=d.color or gp_color,
                                 dashed=not is_last,
                                 alpha=1.0 if is_last else gp_previous_alpha,
                                 **gp_style)
        all_glide_planes.append(segments_per_dislocation)

        # Save to the image files (.svg for viewing, .pdf ready to be included
        # in the LaTeX sources of the paper).
        # Numbered by PANEL, not by the position in `dislocations`: a merge
        # takes an insertion back but keeps its figure, so with coincident
        # cores there are more panels than dislocations in the final
        # configuration. With the six definitions below no two cores coincide,
        # so the panels are simply d_1 ... d_6.
        panel = n_ready_dislocations + len(ls)
        for extension in ("svg", "pdf"):
            filename = f"{filename_prefix}_dislocation_{panel}.{extension}"
            fig.savefig(filename, bbox_inches="tight")
            print(f"Image saved to {filename}")
        # Show image, if enabled.
        if show_img:
            plt.show()

        ls.append(l)
        all_dislocation_states.append(current_dislocations)

    print("Convergence history (max||Psi|| [A], max||dx|| [A]) per dislocation:")
    for i, c in enumerate(all_convergence, start=n_ready_dislocations + 1):
        print(f"  dislocation {i}: {c}")

    if is_save_state:
        with open(f"state_{timestamp}.pkl", "wb") as f:
            state = {
                "l": ls,
                "dislocations": all_dislocation_states,
                "convergence": all_convergence,
                # The glide planes as drawn in the figures (clipped to the
                # crystal): one entry per panel, and inside it one list of
                # polyline pieces per dislocation drawn in that panel.
                "glide_planes": all_glide_planes,
                "method": method,
                "n_points": n_points,
                "alpha": alpha,
                "tol": tol,
                # So that the convergence plot can paint every dislocation in
                # the colour it wears in the lattice figures.
                "colors": DISLOCATION_COLORS,
            }
            pickle.dump(state, f)


if __name__ == "__main__":
    default_params = params.read_default_params()
    main(default_params)
