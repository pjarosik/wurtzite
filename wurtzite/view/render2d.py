"""
The 2D display: the lattice, the tee symbols of the dislocations and their
glide planes, drawn with matplotlib the way the examples of article2026 draw
them (`2_dislocations_merge.py: draw()`), together with the transform that
takes a point of the picture to lattice coordinates -- which is what lets a
click in a browser be read as a position in the crystal.

No pyplot here: the figures are created directly (`matplotlib.figure.Figure`),
so nothing accumulates in the pyplot registry of a long-running server, and
the functions may be called from any thread (one at a time: see `LOCK`).
"""
import base64
import io
import threading

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import wurtzite.visualization as _vis
from wurtzite.dislocations.glide_planes import (
    clip_glide_plane, draw_glide_plane,
)

# matplotlib is not thread-safe; every rendering goes through this lock.
LOCK = threading.RLock()

MIME = {
    "svg": "image/svg+xml",
    "png": "image/png",
    "pdf": "application/pdf",
}

DEFAULT_OPTIONS = dict(
    # Margin around the atoms [A].
    margin=5.0,
    # plot_atoms_2d: the radius of an atom is its van der Waals radius times
    # this.
    atom_scale=0.2,
    atom_opacity=1.0,
    bond_color="#000000",
    bond_width=1.5,
    bond_opacity=1.0,
    # Indices of the atoms.
    numbers=False,
    number_size=8.0,
    axes=True,
    background="#ffffff",
    # The tee symbols and the glide planes.
    show_dislocations=True,
    show_glide_planes=True,
    tee_scale=0.5,
    # Glide planes are not drawn closer than this to a core [A].
    glide_plane_core_radius=1.0,
    # Inches per Angstroem; the size of the figure follows from the lattice.
    inch_per_angstrom=0.2,
    dpi=100,
)


def merge_options(options=None):
    result = dict(DEFAULT_OPTIONS)
    if options:
        unknown = set(options) - set(DEFAULT_OPTIONS)
        if unknown:
            raise ValueError(f"unknown display options: {sorted(unknown)}")
        result.update(options)
    return result


def limits(crystal, margin=5.0):
    """The field of view: the atoms plus `margin` [A]."""
    xy = np.asarray(crystal.coordinates, dtype=float)[:, :2]
    return ((float(xy[:, 0].min() - margin), float(xy[:, 0].max() + margin)),
            (float(xy[:, 1].min() - margin), float(xy[:, 1].max() + margin)))


def draw(crystal, dislocations=(), glide_planes=None, options=None,
         xlim=None, ylim=None):
    """
    Draws the lattice with its dislocations.

    :param crystal: `wurtzite.model.Crystal` (None: an empty figure)
    :param dislocations: the dislocations as they stand in `crystal`
      (`Insertion.dislocations`)
    :param glide_planes: one polyline (n, 3) per dislocation
      (`Insertion.glide_planes`), or None
    :param options: see DEFAULT_OPTIONS
    :return: (fig, ax)
    """
    o = merge_options(options)
    with LOCK:
        fig = Figure()
        FigureCanvasAgg(fig)
        ax = fig.add_subplot()
        fig.patch.set_facecolor(o["background"])
        ax.set_facecolor(o["background"])
        if crystal is None or len(crystal.coordinates) == 0:
            fig.set_size_inches(8, 5)
            ax.set_axis_off()
            return fig, ax
        if xlim is None or ylim is None:
            xlim, ylim = limits(crystal, o["margin"])
        k = o["inch_per_angstrom"]
        figsize = (max((xlim[1] - xlim[0]) * k, 1.0),
                   max((ylim[1] - ylim[0]) * k, 1.0))
        fig.set_dpi(o["dpi"])
        _vis.plot_atoms_2d(
            crystal, fig=fig, ax=ax, xlim=list(xlim), ylim=list(ylim),
            figsize=figsize, alpha=o["atom_opacity"],
            atom_scale=o["atom_scale"], label_indices=bool(o["numbers"]))
        # plot_atoms_2d has no say on these; restyle what it has drawn.
        for line in ax.lines:
            line.set_color(o["bond_color"])
            line.set_linewidth(o["bond_width"])
            line.set_alpha(o["bond_opacity"])
        for text in ax.texts:
            text.set_fontsize(o["number_size"])

        dislocations = list(dislocations or [])
        if dislocations and o["show_dislocations"]:
            for d in dislocations:
                _vis.display_tee_2d(ax, d, scale=o["tee_scale"])
        if (dislocations and glide_planes is not None
                and o["show_glide_planes"]):
            cores = [np.asarray(d.position, dtype=float).ravel()[:2]
                     for d in dislocations]
            last = len(dislocations) - 1
            for i, (d, plane) in enumerate(zip(dislocations, glide_planes)):
                if plane is None or len(plane) < 2:
                    continue
                for piece in clip_glide_plane(
                        plane, crystal.coordinates, cores,
                        core_radius=o["glide_plane_core_radius"],
                        bbox=(xlim, ylim)):
                    draw_glide_plane(
                        ax, piece, b=d.b,
                        half_plane=getattr(d, "half_plane", None),
                        color=d.color, dashed=(i != last),
                        alpha=1.0 if i == last else 0.5)
        if not o["axes"]:
            ax.set_axis_off()
        return fig, ax


def image_transform(fig, ax):
    """
    The map from the picture to the lattice.

    A point of the picture is given by (u, v), its fractions of the width and
    of the height of the WHOLE picture counted from the top-left corner (what
    a browser gets from a mouse event and the bounding box of an <img>).
    Then

        x = x0 + u * dx,   y = y0 + v * dy

    The fractions do not depend on the resolution or on the format (SVG, PNG)
    the figure is saved in, as long as it is saved whole, i.e. without
    bbox_inches="tight".

    :return: dict(x0, dx, y0, dy, axes=[u0, v0, u1, v1]) -- `axes` is the
      rectangle of the axes, in the same fractions
    """
    with LOCK:
        fig.canvas.draw()
        width, height = fig.bbox.width, fig.bbox.height
        inv = ax.transData.inverted()
        x0, y0 = inv.transform((0.0, height))  # top-left of the picture
        x1, y1 = inv.transform((width, 0.0))  # bottom-right
        box = ax.get_window_extent()
        return dict(
            x0=float(x0), dx=float(x1 - x0), y0=float(y0), dy=float(y1 - y0),
            axes=[float(box.x0 / width), float(1.0 - box.y1 / height),
                  float(box.x1 / width), float(1.0 - box.y0 / height)],
            aspect=float(width / height))


def to_lattice(transform, u, v):
    """(u, v) of the picture -> (x, y) of the lattice; see image_transform."""
    return (transform["x0"] + u * transform["dx"],
            transform["y0"] + v * transform["dy"])


def to_picture(transform, x, y):
    """(x, y) of the lattice -> (u, v) of the picture."""
    return ((x - transform["x0"]) / transform["dx"],
            (y - transform["y0"]) / transform["dy"])


def save(fig, fmt="svg", tight=False):
    """The figure as bytes. `tight` crops it to its contents -- for export
    only: a cropped picture no longer matches `image_transform`."""
    if fmt not in MIME:
        raise ValueError(f"unsupported figure format: {fmt!r} "
                         f"(supported: {sorted(MIME)})")
    with LOCK:
        buffer = io.BytesIO()
        kwargs = dict(format=fmt, facecolor=fig.get_facecolor())
        if tight:
            kwargs["bbox_inches"] = "tight"
        if fmt == "svg":
            # No date and no random ids: the same lattice gives the same
            # bytes.
            kwargs["metadata"] = {"Date": None}
            with matplotlib.rc_context({"svg.hashsalt": "wurtzite.view"}):
                fig.savefig(buffer, **kwargs)
        else:
            fig.savefig(buffer, **kwargs)
        return buffer.getvalue()


def render_view(crystal, dislocations=(), glide_planes=None, options=None,
                fmt="svg"):
    """
    Everything a client needs to show the 2D display and to read clicks on
    it: the picture as a data URL and its transform.
    """
    if fmt not in ("svg", "png"):
        raise ValueError("the 2D display is served as svg or png")
    with LOCK:
        fig, ax = draw(crystal, dislocations, glide_planes, options)
        empty = crystal is None or len(crystal.coordinates) == 0
        transform = None if empty else image_transform(fig, ax)
        data = save(fig, fmt)
        width, height = fig.get_size_inches()
    return dict(
        format=fmt, mime=MIME[fmt], empty=empty,
        image=f"data:{MIME[fmt]};base64,"
              + base64.b64encode(data).decode("ascii"),
        transform=transform, aspect=float(width / height),
        xlim=None if empty else list(ax.get_xlim()),
        ylim=None if empty else list(ax.get_ylim()))
