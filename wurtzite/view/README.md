# wurtzite.view — visual editor of crystal defects

A web-based GUI for inserting dislocations into a lattice with
`wurtzite.dislocations.displace2` / `move_dislocation`, laid out after the
vecds desktop application (menu bar, information line,
display, panel of view controls on the right, status bar).

Two displays of the same lattice:

- **2D** — rendered by matplotlib on the Python side, in the style of the
  figures of `examples/article2026` (atoms, bonds, tee symbols, glide planes);
- **3D** — rendered in the browser with [vtk.js](https://kitware.github.io/vtk-js/).

A click in either display opens the *Dislocation* form with the clicked point
of the current plane filled in.

Python side: standard library + numpy, scipy, matplotlib. Browser side: plain
HTML/CSS/JavaScript, no build step.

## Running

### As an application

```
wurtzite [--window auto|webview|app|electron|browser|none] [--port 8050]
         [--lattice 8x6x1] [--cell B4_GaN]
```

(`python -m wurtzite` and `python -m wurtzite.view` are the same; the
`wurtzite` command is there after `pip install -e .`.)

By default the editor is shown in its own window by
[pywebview](https://pywebview.flowrl.com), an embedded web engine (WebView2 on
Windows, WebKit on macOS, Qt WebEngine on Linux):

```
pip install -e ".[gui]"
```

When pywebview, a web engine for it or a display is missing, the editor is
opened in the default browser instead. `--window` chooses explicitly:
`webview` (the window, or fail), `app` (a Chromium/Chrome/Edge window
without tabs and address bar), `browser`, `electron` (see below), `none`
(only start the server and print its address; `--no-browser` is the same).
**The pywebview window has not been run** (no display where it was written);
what was checked is that the launcher starts the server, calls pywebview and
falls back to the browser when pywebview cannot open a window.

The server binds to `127.0.0.1`; it has **no authentication**, so think twice
before `--host 0.0.0.0`.

From Python: `wurtzite.view.serve(port=8050)` (blocks) or
`server = wurtzite.view.start(port=0)` (background thread; `server.url`,
`server.session`, `server.shutdown()`).

### Electron

An alternative window, for when node is at hand:

```
cd wurtzite/view/electron
npm install
npm start          # or: wurtzite --window electron
```

`main.js` starts `python -m wurtzite.view --port 0 --no-browser` and shows it
in a window. **This wrapper has not been run** (no node/Electron where it was
written).

### In a Jupyter notebook

```python
from wurtzite.view import LatticeView
LatticeView(r)                                  # r = displace2(...)
LatticeView(crystal, dislocations, glide_planes, mode="3d", height=600)
LatticeView(r).save("lattice.html")             # standalone page
```

The cell output is self-contained (an `<iframe srcdoc>` with the picture, the
scene and the scripts inlined) and needs no server. It is a viewer: a click
gives the coordinates as a `DislocationDef(...)` line to copy; inserting by
clicking needs the editor. See `examples/view_lattice.ipynb`.

### vtk.js and working offline

`vtk.js@32.14.0` ships with the package, as
`wurtzite/view/static/vendor/vtk.js` (BSD 3-clause, see `vtk.js.LICENSE` next
to it), so the 3D display of the editor works without network access. If that
file is missing the editor falls back to unpkg.com (with a subresource
integrity hash).

The notebook output loads vtk.js from unpkg.com by default, because embedding
it adds 2.6 MB to every cell output; `LatticeView(..., embed_vtk=True)` puts
the shipped copy into the output instead (use it for `.save("x.html")` files
that have to work offline).

## Using the editor

| vecds | here |
|---|---|
| File ▸ Structure definition ▸ Choose structure | the unit cell (`wurtzite.definitions.CELLS`) |
| File ▸ Open atoms / Close atoms / Save atoms | `.xyz` in, `.xyz` / `.mol2` out; plus a JSON *session* (lattice + dislocations) |
| Display ▸ Reset, Field of view, Background, numbers, light, material, Axis, points, Atoms, Size/Color of bonds, Visibility | same; light, material and field of view apply to 3D |
| Tools ▸ Generate lattice | `wurtzite.generate.create_lattice` |
| Tools ▸ Rotation by Miller indices | 3D: direction `[hkl]` along the screen's X, plane `(uvw)` facing the viewer |
| Tools ▸ Input single dislocation | the *Dislocation* form; submitting it inserts the dislocation (`displace2`) |
| Tools ▸ Move atoms | translation of the whole lattice (only while it holds no dislocations) |
| Settings ▸ Edit settings | solver settings of `displace2` |
| right-hand panel: three rotations, Position X/Y, Distance | same (rotations: 3D only; Distance is the magnification) |

Added: the 2D/3D switch, *Plane Z* (the z given to a clicked point; by default
the middle of the slab), the list of dislocations, *Move last dislocation*
(a distance along its glide line in Burgers vectors, or a target point),
*Undo last operation*, *Save 2D figure* (SVG/PDF/PNG).

Disabled, because the library has no counterpart: Edit structures, HRTEM
images, FE data (import/compute/show/close), Mark atoms (plane, boxes,
cylinder), Toggle marked atoms, choose settings, Vectors (a stub in vecds
too). *Calculate displacement field* and *Add displacement field to
coordinates* are disabled because `displace2` does both when a dislocation is
inserted.

Things to know:

- An insertion takes about a second on 8x6x1 and 30–60 s on 19x13x1; it runs
  as a background job with its progress in the status bar. One job at a time;
  a job cannot be cancelled.
- A dislocation put closer than ε (0.1 Å, Settings) to an existing core is
  inserted into that core; the warnings of the library (no `glide_plane_b`,
  a move off the glide line) are shown when the job ends.
- After every insertion and move the lattice is checked for atoms closer than
  0.5 Å to each other, and a warning is shown if there are any.
- Only the dislocation inserted last can be moved, and not after the session
  was reloaded from a file (a move needs the whole `Insertion`).
- All state lives in the server process: one user, one lattice; it is lost
  when the server stops (save a session first).

## HTTP API

JSON in, JSON out; errors are `{"error": "..."}` with a 4xx status (409: no
lattice / busy / nothing to undo).

| | |
|---|---|
| `GET /api/state` | lattice, dislocations, settings, job, `revision` |
| `GET /api/job` | the background job: `status` (running/done/error), `progress`, `message`, `warnings`, `error` |
| `GET /api/view2d?format=svg\|png` | the 2D picture as a data URL + `transform` (see below) |
| `GET /api/scene` | the 3D scene: atoms, species, bonds, dislocations |
| `GET /api/export/figure?format=svg\|pdf\|png` | the 2D figure (download) |
| `GET /api/export/lattice?format=xyz\|mol2` | the lattice (download) |
| `GET /api/export/session` | lattice + dislocations as JSON (download) |
| `POST /api/lattice` `{dimensions, cell, name, bonds}` | generate a lattice — job |
| `POST /api/dislocations` `{b, position, plane, label, color, glide_plane_b, solver}` | insert — job |
| `POST /api/move` `{cells}` or `{position: [x, y]}` | move the last dislocation — job |
| `POST /api/move/target` `{cells}` | where such a move would end |
| `POST /api/undo`, `/api/close` | back one operation; drop the lattice |
| `POST /api/open` `{content, format: xyz\|session, name}` | load a file |
| `POST /api/translate` `{vector}` | move all atoms |
| `POST /api/structure` `{cell}`, `/api/plane` `{z}`, `/api/display` `{...}`, `/api/solver` `{...}` | settings |
| `POST /api/pick` `{x, y}` | nearest atom |
| `POST /api/miller` `{direction, plane}` | Cartesian direction and plane normal |

Job endpoints answer `202` at once; poll `GET /api/job`.

**Reading a click on the 2D picture.** `transform = {x0, dx, y0, dy, axes}`:
for a point at the fractions `(u, v)` of the width and height of the picture,
counted from its top-left corner, `x = x0 + u*dx`, `y = y0 + v*dy`; `axes` is
the rectangle of the plot area in the same fractions. This holds for the SVG
and the PNG alike (`wurtzite.view.render2d.image_transform`).

Requests with a foreign `Host` or `Origin` header are refused (403), so that
another web page open in the same browser cannot drive the editor.

## Files

- `session.py` — the editor without its window (`Session`): history of
  `Insertion`s, jobs, validation; usable from Python directly
- `render2d.py`, `scene.py` — the 2D figure with its transform; the 3D scene
- `formats.py` — xyz, mol2, session
- `server.py`, `__main__.py` — HTTP server and command line
- `embed.py` — `LatticeView`
- `static/` — `index.html`, `app.js` (menus, dialogs), `view2d.js`,
  `view3d.js` (the two displays, shared with `LatticeView`), `app.css`
- `electron/` — the desktop wrapper

## Tests

```
python3 -m unittest discover -s tests
```

They run the rendering, the click transform, the formats and every endpoint
against a running server (about 20 s). **The JavaScript is not executed by
them** — it has been checked by reading only.
