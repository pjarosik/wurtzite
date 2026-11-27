"""
The display of a lattice with dislocations as a self-contained piece of HTML,
for Jupyter notebooks: the same 2D and 3D components the editor uses
(static/view2d.js, static/view3d.js), with the data inlined, so that no
server is needed to show it.

    from wurtzite.view import LatticeView
    LatticeView(r.crystal, r.dislocations, r.glide_planes)   # last line of a cell
    LatticeView(r)                                           # r: an Insertion

The 2D display works offline; the 3D one loads vtk.js from a CDN when it is
first shown.
"""
import html
import json
import os

from wurtzite.view import render2d, scene

_STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

VTK_JS_URL = "https://unpkg.com/vtk.js@32.14.0/vtk.js"
VTK_JS_INTEGRITY = ("sha384-XQ8zxlcz1ibE+kvkOOJ1V9YU59JWI6uYyK8tSiGAlX0Nmutn"
                    "z6PsA1Dpn8sA2VJx")

_CSS = """
html, body { height: 100%; margin: 0; }
body { display: flex; flex-direction: column; background: #fff; color: #1c1c1c;
  font: 13px/1.35 system-ui, "Segoe UI", Ubuntu, Helvetica, Arial, sans-serif; }
.bar { flex: none; display: flex; gap: 10px; align-items: center;
  padding: 3px 6px; background: #efefef; border-bottom: 1px solid #c8c8c8; }
.bar button { font: inherit; border: 1px solid #a8a8a8; background: #f8f8f8;
  padding: 1px 12px; cursor: pointer; }
.bar button.active { background: #3a78c2; border-color: #2d629f; color: #fff; }
.bar .grow { flex: 1 1 auto; }
#coords, #picked { font-variant-numeric: tabular-nums; }
.views { position: relative; flex: 1 1 auto; min-height: 0; }
.view { position: absolute; top: 0; right: 0; bottom: 0; left: 0; }
.view[hidden] { display: none; }
#view2d { cursor: crosshair; }
#hint { position: absolute; left: 50%; top: 50%; max-width: 80%;
  transform: translate(-50%, -50%); padding: 8px 14px; text-align: center;
  color: #555; background: rgba(255, 255, 255, .92); border: 1px solid #d0d0d0;
  pointer-events: none; }
#hint:empty { display: none; }
.foot { flex: none; display: flex; gap: 8px; align-items: center;
  padding: 3px 6px; background: #efefef; border-top: 1px solid #c8c8c8; }
.foot input { flex: 1 1 auto; font: 12px ui-monospace, Menlo, Consolas, monospace;
  border: 1px solid #bdbdbd; padding: 2px 4px; min-width: 0; }
"""

# The glue between the two components and the inlined data.
_JS = r"""
(function () {
  'use strict';
  var data = JSON.parse(document.getElementById('data').textContent);
  function $(id) { return document.getElementById(id); }
  function fmt(v) { return Number(v).toFixed(4); }
  var mode = null, view3d = null, loading = null;

  function picked(p) {
    if (!p || p.inside === false) { return; }
    var z = data.scene.plane_z;
    $('picked').value = 'wurtzite.model.DislocationDef(b=[1, 0, 0], position=[' +
      fmt(p.x) + ', ' + fmt(p.y) + ', ' + fmt(z) + '], plane=(0, 0, 1))';
  }
  function hover(p) {
    $('coords').textContent = p ? 'x = ' + fmt(p.x) + '  y = ' + fmt(p.y) +
      '  z = ' + fmt(data.scene.plane_z) : '';
  }
  var callbacks = {onClick: picked, onHover: hover};

  var view2d = new WztView.View2D($('view2d'), callbacks);
  view2d.setImage(data.view2d);

  function loadVtk() {
    if (!loading) {
      loading = new Promise(function (resolve) {
        if (WztView.View3D.available()) { resolve(true); return; }
        var s = document.createElement('script');
        s.src = data.vtk.url;
        if (data.vtk.integrity) {
          s.integrity = data.vtk.integrity;
          s.crossOrigin = 'anonymous';
        }
        s.onload = function () { resolve(WztView.View3D.available()); };
        s.onerror = function () { resolve(false); };
        document.head.appendChild(s);
      });
    }
    return loading;
  }

  function show(newMode) {
    mode = newMode;
    $('b2d').className = mode === '2d' ? 'active' : '';
    $('b3d').className = mode === '3d' ? 'active' : '';
    $('view2d').hidden = mode !== '2d';
    $('view3d').hidden = mode !== '3d';
    $('hint').textContent = '';
    if (mode !== '3d') { return; }
    if (view3d) { view3d.resize(); view3d.render(); return; }
    $('hint').textContent = 'Loading vtk.js\u2026';
    loadVtk().then(function (ok) {
      if (ok && !view3d) {
        view3d = new WztView.View3D($('view3d'), callbacks);
        if (view3d.ready) { view3d.setScene(data.scene, data.options, false); }
      }
      var problem = ok && view3d.ready ? '' :
        'The 3D display needs vtk.js, which could not be ' +
        (ok ? 'started (' + view3d.error + ').' :
              'loaded from the network.') + ' The 2D display works without it.';
      if (problem) { view3d = null; }
      if (mode === '3d') { $('hint').textContent = problem; }
    });
  }
  $('b2d').addEventListener('click', function () { show('2d'); });
  $('b3d').addEventListener('click', function () { show('3d'); });
  $('reset').addEventListener('click', function () {
    if (mode === '2d') { view2d.reset(); }
    else if (view3d) { view3d.resetCamera(); }
  });
  show(data.mode === '3d' ? '3d' : '2d');
})();
"""


def _read(name):
    with open(os.path.join(_STATIC, name), encoding="utf-8") as f:
        return f.read()


def _json_for_script(data):
    """JSON that is safe inside a <script> element."""
    text = json.dumps(data)
    return (text.replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("&", "\\u0026").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


class LatticeView:
    """
    A lattice with its dislocations, displayed in a notebook cell: 2D
    (matplotlib, as in the figures of the paper) and 3D (vtk.js), switched
    with the buttons above the picture.

    A click in the picture gives the coordinates of the point in the current
    plane, as a ready `DislocationDef(...)` line to copy into the notebook --
    there is no server behind the cell to insert it; for that use the editor,
    `python -m wurtzite.view`.

    :param crystal: `wurtzite.model.Crystal`, or an `Insertion` (what
      `displace2`/`move_dislocation` return), in which case `dislocations`
      and `glide_planes` are taken from it
    :param dislocations: the dislocations as they stand in the crystal
    :param glide_planes: one polyline per dislocation, or None
    :param mode: "2d" or "3d" -- the display shown first
    :param height: height of the cell output [px]
    :param plane_z: z of the plane a click is read in
    :param options: display options, see `render2d.DEFAULT_OPTIONS`
    :param embed_vtk: put the copy of vtk.js that ships with the package
      (static/vendor/vtk.js, 2.6 MB) into the output, so that the 3D display
      works without network access. Off by default: it is added to every
      cell output, and the notebook file grows by that much each time.
    """

    def __init__(self, crystal, dislocations=None, glide_planes=None,
                 mode="2d", height=520, plane_z=0.0, options=None,
                 embed_vtk=False):
        if hasattr(crystal, "crystal") and hasattr(crystal, "dislocations"):
            insertion = crystal
            crystal = insertion.crystal
            if dislocations is None:
                dislocations = insertion.dislocations
                if glide_planes is None:
                    glide_planes = getattr(insertion, "glide_planes", None)
        if mode not in ("2d", "3d"):
            raise ValueError('mode should be "2d" or "3d"')
        self.crystal = crystal
        self.dislocations = list(dislocations or [])
        self.glide_planes = glide_planes
        self.mode = mode
        self.height = int(height)
        self.embed_vtk = bool(embed_vtk)
        self.plane_z = float(plane_z)
        self.options = render2d.merge_options(options)

    def data(self):
        """What the page is built from (JSON-able)."""
        return dict(
            mode=self.mode,
            view2d=render2d.render_view(
                self.crystal, self.dislocations, self.glide_planes,
                options=self.options, fmt="svg"),
            scene=scene.build_scene(
                self.crystal, self.dislocations, self.glide_planes,
                plane_z=self.plane_z, tee_scale=self.options["tee_scale"]),
            options=dict(self.options, light=True, material=True, fov=30),
            vtk=dict(url=VTK_JS_URL, integrity=VTK_JS_INTEGRITY))

    def to_html(self):
        """A complete HTML document showing the lattice."""
        return (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            "<title>wurtzite lattice</title>"
            f"<style>{_CSS}</style></head><body>"
            '<div class="bar"><button type="button" id="b2d">2D</button>'
            '<button type="button" id="b3d">3D</button>'
            '<button type="button" id="reset">Reset view</button>'
            '<span class="grow"></span><span id="coords"></span></div>'
            '<div class="views"><div id="view2d" class="view"></div>'
            '<div id="view3d" class="view" hidden></div>'
            '<div id="hint"></div></div>'
            '<div class="foot"><label for="picked">Clicked point:</label>'
            '<input id="picked" type="text" readonly '
            'placeholder="click in the lattice"></div>'
            '<script type="application/json" id="data">'
            f"{_json_for_script(self.data())}</script>"
            f"{self._vtk_script()}"
            f"<script>{_read('view2d.js')}</script>"
            f"<script>{_read('view3d.js')}</script>"
            f"<script>{_JS}</script></body></html>\n")

    def _vtk_script(self):
        if not self.embed_vtk:
            return ""
        # "</script" may not appear inside a <script> element; in JavaScript
        # source "<\/script" is the same text.
        return ("<script>"
                + _read(os.path.join("vendor", "vtk.js")).replace(
                    "</script", "<\\/script")
                + "</script>")

    def save(self, path):
        """Writes the display as a standalone .html file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_html())
        return path

    def _repr_html_(self):
        # An <iframe> keeps the styles and scripts of the display apart from
        # those of the notebook.
        return (
            f'<iframe srcdoc="{html.escape(self.to_html(), quote=True)}" '
            f'style="width: 100%; height: {self.height}px; '
            'border: 1px solid #c8c8c8;" '
            'sandbox="allow-scripts" '
            'title="wurtzite lattice"></iframe>')
