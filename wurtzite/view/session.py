"""
The state of the editor: the lattice, the dislocations inserted so far (as a
history of `Insertion` objects, so that the last insertion can be undone and
the last dislocation moved), the display settings, and the background job
that is modifying it.

One `Session` serves one user. All of it is plain Python -- the HTTP server
(server.py) is a thin layer over the methods below, and they can be used
without it.
"""
import dataclasses
import re
import sys
import threading
import time
import traceback
from typing import List, Optional

import numpy as np
import matplotlib.colors

import wurtzite.generate
from wurtzite.definitions import CELLS, get_atom_by_number, get_cell_by_name
from wurtzite.model import DislocationDef
from wurtzite.view import formats, render2d, scene

# Colours given to consecutive dislocations unless the user picks one.
COLORS = ["#a52a2a", "#2a78d6", "#0b6b3a", "#9467bd", "#ff7f0e", "#17becf"]

DEFAULT_SOLVER = dict(
    # displace2(): a dislocation put closer than this [A] to an existing core
    # goes INTO that core.
    epsilon=0.1,
    n_iters=20,
    n_points=1000,
    method="newton",
    alpha=1.0,
    tol=1e-3,
    bond_tolerance=0.77,
)
SOLVER_METHODS = ("newton", "picard")


class SessionError(Exception):
    """A request that cannot be carried out; `status` is the HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def parse_vector(value, n=3, name="vector"):
    """
    Three numbers from what a user may type: a list, "1 0 0", "1, 0, 0",
    "[-1 -1 0]", or the compact Miller notation "[100]", "(001)", "-1-10".
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        tokens = list(value)
    else:
        text = str(value).strip().strip("[](){}<>").strip()
        tokens = [t for t in re.split(r"[\s,;]+", text) if t]
        if len(tokens) == 1 and re.fullmatch(r"(?:[-+]?\d){%d}" % n,
                                             tokens[0]):
            tokens = re.findall(r"[-+]?\d", tokens[0])
    try:
        result = [float(t) for t in tokens]
    except (TypeError, ValueError):
        raise SessionError(f"{name}: cannot read {value!r} as {n} numbers")
    if len(result) != n or not all(np.isfinite(result)):
        raise SessionError(f"{name}: expected {n} numbers, got {value!r}")
    return result


def _number(value, name, minimum=None, maximum=None, integer=False):
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise SessionError(f"{name}: {value!r} is not a number")
    if not np.isfinite(result):
        raise SessionError(f"{name}: {value!r} is not a finite number")
    if integer:
        if result != int(result):
            raise SessionError(f"{name}: {value!r} is not an integer")
        result = int(result)
    if minimum is not None and result < minimum:
        raise SessionError(f"{name} should be at least {minimum}")
    if maximum is not None and result > maximum:
        raise SessionError(f"{name} should be at most {maximum}")
    return result


def _hex(color):
    return matplotlib.colors.to_hex(color)


@dataclasses.dataclass
class Entry:
    """One state of the lattice in the history."""
    crystal: object
    dislocations: list = dataclasses.field(default_factory=list)
    glide_planes: list = dataclasses.field(default_factory=list)
    # The Insertion that produced this state; None for a lattice that was
    # generated or read from a file. Moving a dislocation needs it.
    insertion: object = None
    # The dislocations as the user defined them, one dict per dislocation.
    definitions: list = dataclasses.field(default_factory=list)
    # What produced this state: generate / open / insert / move / translate.
    operation: str = ""
    name: str = ""
    messages: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Job:
    id: int
    kind: str
    title: str
    status: str = "running"  # running | done | error
    progress: Optional[float] = None  # 0..1 when known
    message: str = ""
    error: Optional[str] = None
    warnings: List[str] = dataclasses.field(default_factory=list)
    started: float = dataclasses.field(default_factory=time.time)
    finished: Optional[float] = None

    def to_dict(self):
        end = self.finished if self.finished is not None else time.time()
        return dict(id=self.id, kind=self.kind, title=self.title,
                    status=self.status, progress=self.progress,
                    message=self.message, error=self.error,
                    warnings=list(self.warnings),
                    elapsed=round(end - self.started, 2))


class _ProgressStream:
    """
    Stands in for sys.stdout while a job runs. The library reports where it is
    by printing ("Integration path: 12\\r"); what the thread of the job prints
    is read as its progress, everything else goes to the real stdout.
    """
    _PATH = re.compile(r"(Integration path|Move path): (\d+)")
    _STEP = re.compile(r"(Step|Step \(with jacobian\)|Trapezoid step): (\d+)")

    def __init__(self, original, thread_id, job, n_atoms):
        self._original = original
        self._thread_id = thread_id
        self._job = job
        self._n_atoms = max(int(n_atoms), 1)

    def write(self, text):
        if threading.get_ident() != self._thread_id:
            return self._original.write(text)
        for line in re.split(r"[\r\n]+", text):
            line = line.strip()
            if not line:
                continue
            m = self._PATH.match(line)
            if m:
                i = int(m.group(2)) + 1
                self._job.progress = min(i / self._n_atoms, 1.0)
                self._job.message = (f"displacing the atoms: "
                                     f"{i}/{self._n_atoms}")
                continue
            m = self._STEP.match(line)
            if m:
                self._job.message = f"tracing the cut: step {m.group(2)}"
                continue
            self._job.message = line[:200]
        return len(text)

    def flush(self):
        self._original.flush()

    def __getattr__(self, name):
        return getattr(self._original, name)


_stdout_lock = threading.Lock()


class Session:
    def __init__(self, cell="B4_GaN"):
        self._lock = threading.RLock()
        self.cell_name = get_cell_by_name(cell).name
        self.history: List[Entry] = []
        self.revision = 0
        self.plane_z = 0.0
        self.display = dict(render2d.DEFAULT_OPTIONS)
        self.solver = dict(DEFAULT_SOLVER)
        self.job: Optional[Job] = None
        self._job_counter = 0
        self._thread = None
        self._cache = {}
        self._label_counter = 0

    # -- reading ------------------------------------------------------------

    @property
    def current(self) -> Optional[Entry]:
        with self._lock:
            return self.history[-1] if self.history else None

    def _require_lattice(self) -> Entry:
        entry = self.current
        if entry is None:
            raise SessionError("There is no lattice: generate one first "
                               "(Tools > Generate lattice).", 409)
        return entry

    def _dislocation_rows(self, entry):
        rows = []
        for i, d in enumerate(entry.dislocations):
            definition = (entry.definitions[i]
                          if i < len(entry.definitions) else {})
            rows.append(dict(
                index=i, label=str(d.label), color=_hex(d.color),
                position=np.asarray(d.position, float).ravel().tolist(),
                b=definition.get("b"), plane=definition.get("plane"),
                glide_plane_b=definition.get("glide_plane_b"),
                merged_with=definition.get("merged_with"),
                b_cartesian=np.asarray(d.b, float).ravel().tolist()))
        return rows

    def state(self):
        with self._lock:
            entry = self.current
            lattice = None
            dislocations = []
            messages = []
            can_move = False
            if entry is not None:
                c = np.asarray(entry.crystal.coordinates, dtype=float)
                lattice = dict(
                    name=entry.name, cell=entry.crystal.cell.name,
                    n_atoms=int(len(c)),
                    n_bonds=int(len(entry.crystal.bonds)),
                    bounds=[c[:, 0].min(), c[:, 0].max(), c[:, 1].min(),
                            c[:, 1].max(), c[:, 2].min(), c[:, 2].max()])
                dislocations = self._dislocation_rows(entry)
                messages = list(entry.messages)
                can_move = entry.insertion is not None
            cell = get_cell_by_name(self.cell_name)
            n = len(dislocations)
            return dict(
                revision=self.revision,
                structure=self.cell_name,
                cell=dict(name=cell.name, dimensions=list(cell.dimensions),
                          miller_to_cartesian=cell.miller_to_cartesian
                          .tolist()),
                cells=[c.name for c in CELLS],
                lattice=lattice, dislocations=dislocations,
                messages=messages, plane_z=self.plane_z,
                can_undo=len(self.history) > 1, can_move=can_move,
                operation=entry.operation if entry else None,
                next_dislocation=dict(
                    label=f"$d_{{{n + 1}}}$" if n + 1 > 9 else f"$d_{n + 1}$",
                    color=COLORS[n % len(COLORS)]),
                display=dict(self.display), solver=dict(self.solver),
                solver_methods=list(SOLVER_METHODS),
                job=self.job.to_dict() if self.job else None)

    def job_state(self):
        with self._lock:
            return dict(revision=self.revision,
                        job=self.job.to_dict() if self.job else None)

    def view2d(self, fmt="svg"):
        """The 2D display: see render2d.render_view."""
        with self._lock:
            entry = self.current
            key = ("view2d", self.revision, fmt)
            cached = self._cache.get(key)
        if cached is None:
            if entry is None:
                cached = render2d.render_view(None, options=self.display,
                                              fmt=fmt)
            else:
                cached = render2d.render_view(
                    entry.crystal, entry.dislocations, entry.glide_planes,
                    options=self.display, fmt=fmt)
            with self._lock:
                self._cache = {k: v for k, v in self._cache.items()
                               if k[1] == self.revision}
                self._cache[key] = cached
        result = dict(cached)
        result["revision"] = key[1]
        result["plane_z"] = self.plane_z
        return result

    def scene(self):
        """The 3D display: see scene.build_scene."""
        with self._lock:
            entry = self.current
            revision, z = self.revision, self.plane_z
            tee_scale = self.display["tee_scale"]
        if entry is None:
            result = scene.build_scene(None, plane_z=z)
        else:
            result = scene.build_scene(
                entry.crystal, entry.dislocations, entry.glide_planes,
                plane_z=z, tee_scale=tee_scale)
        result["revision"] = revision
        return result

    def figure(self, fmt="svg"):
        """The 2D figure for export, cropped to its contents."""
        entry = self._require_lattice()
        with render2d.LOCK:
            fig, _ = render2d.draw(entry.crystal, entry.dislocations,
                                   entry.glide_planes, options=self.display)
            return render2d.save(fig, fmt, tight=True)

    def pick(self, x, y):
        """The atom nearest to (x, y) in the projection on OXY."""
        entry = self._require_lattice()
        x, y = _number(x, "x"), _number(y, "y")
        c = np.asarray(entry.crystal.coordinates, dtype=float)
        dist = np.linalg.norm(c[:, :2] - np.asarray([x, y])[None], axis=1)
        i = int(np.argmin(dist))
        nr = int(entry.crystal.atomic_number[i])
        return dict(
            x=x, y=y, z=self.plane_z,
            atom=dict(index=i, number=nr,
                      symbol=get_atom_by_number(nr).symbol,
                      position=c[i].tolist(), distance=float(dist[i])))

    def miller(self, direction, plane):
        """Cartesian direction of the Miller direction [hkl] and the normal
        of the plane (uvw), in the cell of the current structure."""
        cell = get_cell_by_name(self.cell_name)
        d = np.asarray(cell.to_cartesian_indices(
            np.asarray(parse_vector(direction, name="direction"))), float)
        n = cell.cartesian_to_miller.T.dot(
            np.asarray(parse_vector(plane, name="plane")))
        if np.linalg.norm(d) == 0 or np.linalg.norm(n) == 0:
            raise SessionError("the Miller indices should not be all zero")
        return dict(direction=(d / np.linalg.norm(d)).tolist(),
                    normal=(n / np.linalg.norm(n)).tolist())

    def export_lattice(self, fmt="xyz"):
        entry = self._require_lattice()
        try:
            return formats.write(entry.crystal, fmt, name=entry.name)
        except ValueError as e:
            raise SessionError(str(e))

    def export_session(self):
        entry = self._require_lattice()
        return formats.write_session(
            entry.crystal, entry.dislocations, entry.glide_planes,
            entry.definitions, name=entry.name,
            extra=dict(plane_z=self.plane_z))

    # -- changing -----------------------------------------------------------

    def _touch(self):
        self.revision += 1

    def _push(self, entry):
        with self._lock:
            self.history.append(entry)
            self._touch()

    def _check_idle(self):
        if self.job is not None and self.job.status == "running":
            raise SessionError(
                f"Busy: {self.job.title} is still running.", 409)

    def set_structure(self, cell):
        try:
            name = get_cell_by_name(str(cell)).name
        except KeyError:
            raise SessionError(f"unknown structure: {cell!r}")
        with self._lock:
            self.cell_name = name
            self._touch()
        return self.state()

    def set_plane(self, z):
        with self._lock:
            self.plane_z = _number(z, "z")
            self._touch()
        return self.state()

    def set_display(self, options):
        if not isinstance(options, dict):
            raise SessionError("display options should be an object")
        new = dict(self.display)
        for key, value in options.items():
            if key not in render2d.DEFAULT_OPTIONS:
                raise SessionError(f"unknown display option: {key!r}")
            default = render2d.DEFAULT_OPTIONS[key]
            if isinstance(default, bool):
                new[key] = bool(value)
            elif isinstance(default, (int, float)):
                new[key] = _number(value, key, minimum=0.0)
            else:
                if not matplotlib.colors.is_color_like(value):
                    raise SessionError(f"{key}: {value!r} is not a colour")
                new[key] = _hex(value)
        for key in ("atom_opacity", "bond_opacity"):
            new[key] = min(max(new[key], 0.0), 1.0)
        for key in ("inch_per_angstrom", "dpi", "atom_scale"):
            if new[key] <= 0:
                raise SessionError(f"{key} should be positive")
        with self._lock:
            self.display = new
            self._touch()
        return self.state()

    def set_solver(self, settings):
        new = _merge_solver(self.solver, settings)
        with self._lock:
            self.solver = new
        return self.state()

    def close(self):
        """Drops the lattice and the history (File > Close atoms)."""
        with self._lock:
            self._check_idle()
            self.history = []
            self._touch()
        return self.state()

    def undo(self):
        """Back to the state before the last operation."""
        with self._lock:
            self._check_idle()
            if len(self.history) < 2:
                raise SessionError("Nothing to undo.", 409)
            self.history.pop()
            self._touch()
        return self.state()

    def translate(self, vector):
        """Moves all the atoms by a vector (Tools > Move atoms)."""
        v = parse_vector(vector, name="vector")
        with self._lock:
            self._check_idle()
            entry = self._require_lattice()
            if entry.dislocations:
                raise SessionError(
                    "Moving the atoms of a lattice that holds dislocations "
                    "is not supported.", 409)
            self._push(Entry(crystal=entry.crystal.translate(v),
                             operation="translate", name=entry.name))
        return self.state()

    def load(self, content, fmt="xyz", name=""):
        """
        Replaces the lattice with the contents of a file (File > Open atoms):
        "xyz", read in the cell of the current structure, or "session".
        """
        with self._lock:
            self._check_idle()
        try:
            if fmt == "xyz":
                crystal = formats.read_xyz(content, self.cell_name)
                entry = Entry(crystal=crystal, operation="open",
                              name=name or "opened")
            elif fmt == "session":
                data = formats.read_session(content)
                entry = Entry(
                    crystal=data["crystal"],
                    dislocations=data["dislocations"],
                    glide_planes=data["glide_planes"],
                    definitions=data["definitions"], operation="open",
                    name=name or data["name"] or "opened")
            else:
                raise SessionError(f"unsupported input format: {fmt!r} "
                                   "(supported: xyz, session)")
        except (ValueError, KeyError, TypeError) as e:
            raise SessionError(f"Cannot read the file: {e}")
        with self._lock:
            self._check_idle()
            if fmt == "session":
                self.cell_name = entry.crystal.cell.name
                self.plane_z = data["plane_z"]
            else:
                self.plane_z = _mid_z(entry.crystal)
            self.history = [entry]
            self._touch()
        return self.state()

    # -- jobs ---------------------------------------------------------------

    def _start(self, kind, title, work, n_atoms=1):
        """Runs `work(job) -> Entry` in a thread; the entry is pushed on the
        history when it is done."""
        with self._lock:
            self._check_idle()
            self._job_counter += 1
            job = Job(id=self._job_counter, kind=kind, title=title)
            self.job = job

        def run():
            thread_id = threading.get_ident()
            with _stdout_lock:
                original = sys.stdout
                sys.stdout = _ProgressStream(original, thread_id, job,
                                             n_atoms)
                try:
                    entry = work(job)
                    job.warnings.extend(entry.messages)
                    with self._lock:
                        self._push(entry)
                        job.progress = 1.0
                        job.message = "done"
                        job.status = "done"
                except SessionError as e:
                    job.error = str(e)
                    job.status = "error"
                except Exception as e:  # reported to the user, not raised
                    traceback.print_exc(file=sys.stderr)
                    job.error = f"{type(e).__name__}: {e}"
                    job.status = "error"
                finally:
                    job.finished = time.time()
                    sys.stdout = original

        self._thread = threading.Thread(target=run, daemon=True,
                                        name=f"wurtzite-view-{kind}")
        self._thread.start()
        return job.to_dict()

    def wait(self, timeout=None):
        """Blocks until the running job, if any, has finished."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return self.job.to_dict() if self.job else None

    def generate(self, dimensions, cell=None, name="", bonds=True):
        """Starts the generation of a lattice (Tools > Generate lattice)."""
        dims = parse_vector(dimensions, name="dimensions")
        dims = tuple(_number(d, "dimensions", minimum=1, maximum=200,
                             integer=True) for d in dims)
        try:
            cell_def = get_cell_by_name(str(cell or self.cell_name))
        except KeyError:
            raise SessionError(f"unknown structure: {cell!r}")
        name = str(name or "generated")

        def work(job):
            job.message = "generating the lattice"
            crystal = wurtzite.generate.create_lattice(
                dimensions=dims, cell=cell_def, set_bonds=bool(bonds))
            if len(crystal.coordinates) == 0:
                raise SessionError("The lattice came out empty.")
            with self._lock:
                self.cell_name = cell_def.name
                self.plane_z = _mid_z(crystal)
                # A new lattice starts a new history.
                self.history = []
            return Entry(crystal=crystal, operation="generate", name=name)

        return self._start(
            "generate", f"generating {dims[0]}x{dims[1]}x{dims[2]} "
                        f"{cell_def.name}", work)

    def insert(self, b, position, plane=(0, 0, 1), label=None, color=None,
               glide_plane_b=None, **solver):
        """
        Starts the insertion of a dislocation (`displace2`).

        :param b: Burgers vector, Miller indices
        :param position: (x, y, z) [A]
        :param glide_plane_b: Miller direction of the glide plane the
          dislocation is cut along, if not that of `b`
        :param solver: overrides of the solver settings for this insertion
        """
        from wurtzite.dislocations import displace2
        with self._lock:
            self._check_idle()
            entry = self._require_lattice()
            state = self.state()
            settings = dict(self.solver)
        b = parse_vector(b, name="Burgers vector")
        if not any(b):
            raise SessionError("The Burgers vector should not be zero.")
        position = parse_vector(position, name="position")
        plane = tuple(parse_vector(plane, name="plane"))
        if glide_plane_b in (None, "", []):
            glide_plane_b = None
        else:
            glide_plane_b = parse_vector(glide_plane_b, name="glide plane b")
            if not any(glide_plane_b):
                raise SessionError("glide plane b should not be zero")
        label = str(label) if label else state["next_dislocation"]["label"]
        _check_label(label)
        color = color or state["next_dislocation"]["color"]
        if not matplotlib.colors.is_color_like(color):
            raise SessionError(f"{color!r} is not a colour")
        color = _hex(color)
        settings = _merge_solver(settings, solver)
        d_n = DislocationDef(b=b, position=position, plane=plane, label=label,
                             color=color, glide_plane_b=glide_plane_b)
        definition = dict(b=b, plane=list(plane), label=label, color=color,
                          glide_plane_b=glide_plane_b, position=position)

        def work(job):
            job.message = "solving for the positions of the dislocations"
            r = displace2(entry.crystal, entry.dislocations, d_n,
                          glide_planes=entry.glide_planes, **settings)
            messages = []
            definition["merged_with"] = r.merged_with
            if r.merged_with is not None:
                messages.append(
                    f"{label} was put into the core of dislocation "
                    f"{entry.dislocations[r.merged_with].label} "
                    f"(closer than {settings['epsilon']} A).")
            if r.info.get("warning"):
                messages.append("Warning: " + r.info["warning"])
            if "min_distance" not in r.info:   # else already warned
                messages.extend(_lattice_warnings(r.crystal))
            planes = r.glide_planes
            return Entry(
                crystal=r.crystal, dislocations=list(r.dislocations),
                glide_planes=[_finite(p) for p in planes], insertion=r,
                definitions=list(entry.definitions) + [definition],
                operation="insert", name=entry.name, messages=messages)

        return self._start("insert", f"inserting {label}", work,
                           n_atoms=len(entry.crystal.coordinates))

    def move_target(self, cells):
        """Where the last dislocation gets when moved by `cells` Burgers
        vectors along its glide line (negative: against b)."""
        entry = self._require_lattice()
        if entry.insertion is None:
            raise SessionError("There is no dislocation that can be moved.",
                               409)
        cells = _number(cells, "distance")
        r = entry.insertion
        d_here = r.state.ds[-1]
        a = np.asarray(d_here.position, dtype=float).ravel()[:2]
        direction = np.asarray(d_here.b, dtype=float).ravel()[:2]
        direction = direction / np.linalg.norm(direction)
        length = float(np.linalg.norm(np.asarray(
            entry.crystal.cell.to_cartesian_indices(
                np.asarray(r.d_n.b, dtype=float)), dtype=float)))
        return (a + cells * length * direction).tolist()

    def move(self, position=None, cells=None):
        """
        Starts the move of the dislocation inserted last (`move_dislocation`)
        to `position` (x, y), or by `cells` Burgers vectors along its glide
        line.
        """
        from wurtzite.dislocations import move_dislocation
        with self._lock:
            self._check_idle()
            entry = self._require_lattice()
            if entry.insertion is None:
                raise SessionError(
                    "Only a dislocation inserted in this session can be "
                    "moved, and only the last one.", 409)
        if position in (None, "", []):
            if cells in (None, ""):
                raise SessionError("Give the target position or the "
                                   "distance.")
            target = self.move_target(cells)
        else:
            if isinstance(position, str):
                tokens = [t for t in re.split(r"[\s,;]+", position.strip())
                          if t]
            else:
                tokens = list(position)
            target = parse_vector(tokens[:2], n=2, name="position")
        r = entry.insertion
        here = np.asarray(r.state.ds[-1].position, float).ravel()[:2]
        if np.allclose(here, target, atol=1e-9):
            raise SessionError("The dislocation is already there.")
        label = r.d_n.label

        def work(job):
            job.message = "solving for the positions of the dislocations"
            moved = move_dislocation(r, target)
            messages = []
            if moved.info.get("warning"):
                messages.append("Warning: " + moved.info["warning"])
            if "min_distance" not in moved.info:   # else already warned
                messages.extend(_lattice_warnings(moved.crystal))
            definitions = [dict(d) for d in entry.definitions]
            if definitions:
                definitions[-1]["position"] = [
                    target[0], target[1],
                    float(np.asarray(r.d_n.position).ravel()[2])]
                definitions[-1]["merged_with"] = None
            segment = np.asarray([[here[0], here[1], 0.0],
                                  [target[0], target[1], 0.0]])
            planes = moved.glide_planes
            return Entry(
                crystal=moved.crystal, dislocations=list(moved.dislocations),
                glide_planes=[_finite(p) for p in planes], insertion=moved,
                definitions=definitions, operation="move", name=entry.name,
                messages=messages)

        return self._start("move", f"moving {label}", work,
                           n_atoms=len(entry.crystal.coordinates))


# Atoms closer than this [A] to each other: the lattice has collapsed.
MIN_ATOM_DISTANCE = 0.5


def _lattice_warnings(crystal):
    """What is plainly wrong with a lattice an operation has produced."""
    from scipy.spatial import cKDTree
    c = np.asarray(crystal.coordinates, dtype=float)
    if not np.all(np.isfinite(c)):
        return ["Warning: some atoms have no position (not a number); "
                "undo the operation."]
    if len(c) > 1:
        dist, _ = cKDTree(c).query(c, k=2)
        closest = float(dist[:, 1].min())
        if closest < MIN_ATOM_DISTANCE:
            n = int(np.sum(dist[:, 1] < MIN_ATOM_DISTANCE))
            return [f"Warning: {n} atoms ended up closer than "
                    f"{MIN_ATOM_DISTANCE} A to another atom (the closest "
                    f"pair is {closest:.3f} A apart): the lattice did not "
                    "come out right around the dislocation. Undo the "
                    "operation and try another position."]
    return []


def _finite(plane):
    """A glide plane polyline without the vertices that are not numbers."""
    if plane is None:
        return None
    p = np.asarray(plane, dtype=float)
    p = p.reshape(-1, p.shape[-1])
    return p[np.all(np.isfinite(p), axis=1)]


def _carry_glide_planes(planes, crystal, u, cuts):
    """
    The glide planes of the dislocations inserted EARLIER, carried into the
    lattice obtained by displacing the atoms of `crystal` by `u`, the way
    examples/article2026/6_dislocations_8.py does it: they are material
    lines, moved by the displacement field of the operation and torn by the
    cut it makes (`cuts`).

    (`Insertion.glide_planes` cannot be used for them: `displace2` fills it
    with `log.last_glide_planes_displaced`, of which only the LAST entry --
    the cut of the dislocation just inserted -- is a carried glide plane.)
    Display only.
    """
    from wurtzite.dislocations.iterative import displace_glide_plane
    carried = []
    for plane in planes:
        if plane is None or len(plane) < 2:
            carried.append(plane)
            continue
        try:
            with np.errstate(invalid="ignore", divide="ignore"):
                carried.append(np.asarray(displace_glide_plane(
                    plane, atoms_local=crystal.coordinates, u_atoms=u,
                    other_cuts=cuts), dtype=float))
        except Exception:  # a glide plane is display only: keep the old one
            carried.append(plane)
    return carried


def _mid_z(crystal):
    """The plane a click is read in by default: the middle of the slab. (The
    z of a dislocation with its line along OZ does not enter the result of
    displace2; it only places the symbols in the 3D display.)"""
    z = np.asarray(crystal.coordinates, dtype=float)[:, 2]
    return round(float((z.min() + z.max()) / 2.0), 4)


def _merge_solver(base, settings):
    """`base` with the (validated) `settings` put over it."""
    if not isinstance(settings, dict):
        raise SessionError("solver settings should be an object")
    new = dict(base)
    for key, value in settings.items():
        if key not in DEFAULT_SOLVER:
            raise SessionError(f"unknown solver setting: {key!r}")
        if key == "method":
            if value not in SOLVER_METHODS:
                raise SessionError(
                    f"method should be one of {SOLVER_METHODS}")
            new[key] = value
        elif key in ("n_iters", "n_points"):
            new[key] = _number(value, key, minimum=1, integer=True)
        else:
            new[key] = _number(value, key, minimum=0.0)
    return new


def _check_label(label):
    """A label is drawn by matplotlib, which reads $...$ as mathtext: one
    that does not parse would break every later rendering."""
    if len(label) > 60:
        raise SessionError("The name is too long.")
    if "$" not in label:
        return
    from matplotlib.mathtext import MathTextParser
    try:
        with render2d.LOCK:
            MathTextParser("agg").parse(label)
    except Exception as e:
        raise SessionError(f"The name {label!r} is not valid mathtext: {e}")
