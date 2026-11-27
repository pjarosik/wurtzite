/*
 * The 3D display of the lattice, with vtk.js (the global `vtk` of the UMD
 * bundle, loaded from a CDN by the page).
 *
 * A classic script, so that the same file can be inlined into a Jupyter
 * output cell (wurtzite/view/embed.py).
 *
 * The scene is built from the JSON of wurtzite/view/scene.py: atoms as
 * spheres (one glyph actor per chemical element), bonds as tubes, and for
 * every dislocation its line, its tee symbol and its glide plane.
 *
 * A click (press and release without dragging) is reported as the point
 * where the line of sight through the mouse crosses the plane z = plane_z.
 */
(function (global) {
  'use strict';
  var ns = global.WztView = global.WztView || {};
  var CLICK_TOLERANCE = 4;
  var DEG = Math.PI / 180.0;

  // -- small vector helpers ---------------------------------------------------
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul(a, k) { return [a[0] * k, a[1] * k, a[2] * k]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]];
  }
  function norm(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) {
    var n = norm(a);
    return n > 0 ? mul(a, 1.0 / n) : [0, 0, 0];
  }

  /*
   * The frame of the camera for the rotation R = Rz(theta) Ry(phi) Rx(psi) of
   * the model (angles in degrees): the rows of R are the directions, in the
   * model, of the screen's right, of its up and of the line towards the
   * viewer.
   */
  function frameFromAngles(theta, phi, psi) {
    var ct = Math.cos(theta * DEG), st = Math.sin(theta * DEG);
    var cp = Math.cos(phi * DEG), sp = Math.sin(phi * DEG);
    var cs = Math.cos(psi * DEG), ss = Math.sin(psi * DEG);
    return {
      right: [ct * cp, ct * sp * ss - st * cs, ct * sp * cs + st * ss],
      up: [st * cp, st * sp * ss + ct * cs, st * sp * cs - ct * ss],
      back: [-sp, cp * ss, cp * cs]
    };
  }

  /* The inverse of frameFromAngles. */
  function anglesFromFrame(f) {
    var s = Math.min(Math.max(-f.back[0], -1.0), 1.0);
    return {
      theta: Math.atan2(f.up[0], f.right[0]) / DEG,
      phi: Math.asin(s) / DEG,
      psi: Math.atan2(f.back[1], f.back[2]) / DEG
    };
  }

  function available() {
    var v = global.vtk;
    return !!(v && v.Rendering && v.Rendering.Misc &&
              v.Rendering.Misc.vtkGenericRenderWindow &&
              v.Rendering.Core && v.Rendering.Core.vtkGlyph3DMapper &&
              v.Filters && v.Filters.Sources && v.Common &&
              v.Common.DataModel && v.Common.DataModel.vtkPolyData);
  }

  function View3D(container, callbacks) {
    this.container = container;
    this.callbacks = callbacks || {};
    this.scene = null;
    this.options = {};
    this.planeZ = 0.0;
    this.center = [0, 0, 0];
    this.baseDistance = 1.0;
    this.ready = false;
    this.error = null;
    if (!available()) {
      this.error = 'vtk.js is not loaded';
      return;
    }
    try {
      this._init();
      this.ready = true;
    } catch (err) {
      this.error = String(err && err.message ? err.message : err);
    }
  }

  View3D.available = available;
  View3D.frameFromAngles = frameFromAngles;
  View3D.anglesFromFrame = anglesFromFrame;

  View3D.prototype._init = function () {
    var self = this;
    var vtk = global.vtk;
    var container = this.container;
    var grw = this.grw = vtk.Rendering.Misc.vtkGenericRenderWindow
      .newInstance({background: [1, 1, 1], listenWindowResize: false});
    grw.setContainer(container);
    this.renderer = grw.getRenderer();
    this.renderWindow = grw.getRenderWindow();
    this.interactor = grw.getInteractor();
    // The name of this getter changed between releases of vtk.js.
    this.view = (grw.getApiSpecificRenderWindow &&
                 grw.getApiSpecificRenderWindow()) ||
                (grw.getOpenGLRenderWindow && grw.getOpenGLRenderWindow()) ||
                this.interactor.getView();
    var canvas = container.querySelector('canvas');
    if (canvas) {
      canvas.style.display = 'block';
      canvas.style.width = '100%';
      canvas.style.height = '100%';
    }
    this.canvas = canvas;
    grw.resize();
    // The interactor listens to the keyboard of the whole document and has
    // one-letter shortcuts (r: reset, w: wireframe, v: points...), which
    // would fire while the user types in a form. Take them off.
    ['keypress', 'keydown', 'keyup'].forEach(function (type) {
      var name = 'handleKey' + type.charAt(3).toUpperCase() + type.slice(4);
      if (typeof self.interactor[name] === 'function') {
        document.removeEventListener(type, self.interactor[name]);
      }
    });
    var style = this.interactor.getInteractorStyle &&
      this.interactor.getInteractorStyle();
    if (style) { style.handleKeyPress = function () {}; }

    var press = null;
    container.addEventListener('pointerdown', function (e) {
      if (e.button === 0) { press = {x: e.clientX, y: e.clientY}; }
    }, true);
    container.addEventListener('pointercancel', function () {
      press = null;
    }, true);
    container.addEventListener('pointerup', function (e) {
      var p = press;
      press = null;
      if (e.button !== 0) {
        // The other buttons move the camera too (vtk.js: pan, dolly).
        if (self.callbacks.onViewChange) {
          global.setTimeout(function () { self.callbacks.onViewChange(); }, 0);
        }
        return;
      }
      if (!p) { return; }
      var moved = Math.abs(e.clientX - p.x) + Math.abs(e.clientY - p.y);
      if (moved > CLICK_TOLERANCE) {
        if (self.callbacks.onViewChange) { self.callbacks.onViewChange(); }
        return;
      }
      if (self.callbacks.onClick) {
        self.callbacks.onClick(self.pick(e.clientX, e.clientY), e);
      }
    }, true);
    container.addEventListener('pointermove', function (e) {
      if (!press && self.callbacks.onHover) {
        self.callbacks.onHover(self.pick(e.clientX, e.clientY));
      }
    }, true);
    container.addEventListener('wheel', function () {
      if (self.callbacks.onViewChange) {
        global.setTimeout(function () { self.callbacks.onViewChange(); }, 0);
      }
    }, {capture: true, passive: true});
    if (global.ResizeObserver) {
      new global.ResizeObserver(function () { self.resize(); })
        .observe(container);
    } else {
      global.addEventListener('resize', function () { self.resize(); });
    }
  };

  View3D.prototype.resize = function () {
    if (!this.ready) { return; }
    var box = this.container.getBoundingClientRect();
    if (box.width < 1 || box.height < 1) { return; }
    this.grw.resize();
  };

  View3D.prototype.render = function () {
    if (!this.ready) { return; }
    this.renderer.resetCameraClippingRange();
    this.renderWindow.render();
  };

  // -- building the scene -----------------------------------------------------

  function polyData(points, lines) {
    var vtk = global.vtk;
    var pd = vtk.Common.DataModel.vtkPolyData.newInstance();
    pd.getPoints().setData(Float32Array.from(points), 3);
    if (lines) {
      pd.getLines().setData(Uint32Array.from(lines));
    }
    return pd;
  }

  /* An actor showing the lines of `pd` as tubes; as plain lines if the tube
   * filter is not there or fails. */
  function tubeActor(pd, radius, color, opacity) {
    var vtk = global.vtk;
    var mapper = vtk.Rendering.Core.vtkMapper.newInstance();
    var done = false;
    var TubeFilter = vtk.Filters.General && vtk.Filters.General.vtkTubeFilter;
    if (TubeFilter && radius > 0) {
      try {
        var tube = TubeFilter.newInstance(
          {radius: radius, numberOfSides: 8, capping: false});
        tube.setInputData(pd);
        tube.update();
        var out = tube.getOutputData();
        if (out && out.getPoints() && out.getPoints().getNumberOfPoints()) {
          mapper.setInputData(out);
          done = true;
        }
      } catch (err) {
        done = false;
      }
    }
    if (!done) { mapper.setInputData(pd); }
    mapper.setScalarVisibility(false);
    var actor = vtk.Rendering.Core.vtkActor.newInstance();
    actor.setMapper(mapper);
    actor.getProperty().setColor(color[0], color[1], color[2]);
    actor.getProperty().setOpacity(opacity === undefined ? 1.0 : opacity);
    return actor;
  }

  function hexToRgb(color, fallback) {
    var m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(color || '');
    if (!m) { return fallback; }
    return [parseInt(m[1], 16) / 255, parseInt(m[2], 16) / 255,
            parseInt(m[3], 16) / 255];
  }

  /* Cells of a set of polylines laid one after another in one point list. */
  function polylines(pieces) {
    var points = [], lines = [], offset = 0;
    pieces.forEach(function (piece) {
      if (!piece || piece.length < 2) { return; }
      lines.push(piece.length);
      piece.forEach(function (p, i) {
        points.push(p[0], p[1], p[2]);
        lines.push(offset + i);
      });
      offset += piece.length;
    });
    return points.length ? polyData(points, lines) : null;
  }

  /*
   * `scene`: the JSON of scene.build_scene(); `options`: the display
   * settings of the session (see render2d.DEFAULT_OPTIONS), plus `light`,
   * `material`, `fov`. With `keepCamera` the point of view is left as it is.
   */
  View3D.prototype.setScene = function (scene, options, keepCamera) {
    if (!this.ready) { return; }
    var vtk = global.vtk;
    var self = this;
    var o = this.options = options || this.options || {};
    this.scene = scene;
    this.planeZ = scene.plane_z || 0.0;
    var renderer = this.renderer;
    renderer.removeAllViewProps();
    var bg = hexToRgb(o.background, [1, 1, 1]);
    renderer.setBackground(bg[0], bg[1], bg[2]);
    var lighting = o.light !== false;
    var specular = o.material !== false ? 0.3 : 0.0;

    function finish(actor) {
      var p = actor.getProperty();
      p.setLighting(lighting);
      p.setSpecular(specular);
      p.setSpecularPower(30);
      renderer.addActor(actor);
    }

    if (!scene.empty) {
      var atomScale = (o.atom_scale > 0 ? o.atom_scale : 0.2) * 1.5;
      var atomOpacity = o.atom_opacity === undefined ? 1.0 : o.atom_opacity;
      scene.species.forEach(function (sp) {
        var points = [];
        sp.indices.forEach(function (i) {
          var a = scene.atoms[i];
          points.push(a[0], a[1], a[2]);
        });
        var source = vtk.Filters.Sources.vtkSphereSource.newInstance({
          radius: sp.radius * atomScale, thetaResolution: 16,
          phiResolution: 12});
        var mapper = vtk.Rendering.Core.vtkGlyph3DMapper.newInstance(
          {scaling: false, orient: false});
        mapper.setInputData(polyData(points, null), 0);
        mapper.setInputConnection(source.getOutputPort(), 1);
        mapper.setScalarVisibility(false);
        var actor = vtk.Rendering.Core.vtkActor.newInstance();
        actor.setMapper(mapper);
        actor.getProperty().setColor(sp.color[0], sp.color[1], sp.color[2]);
        actor.getProperty().setOpacity(atomOpacity);
        finish(actor);
      });

      if (scene.bonds.length) {
        var all = [], cells = [];
        scene.atoms.forEach(function (a) { all.push(a[0], a[1], a[2]); });
        scene.bonds.forEach(function (b) { cells.push(2, b[0], b[1]); });
        var bondRadius = (o.bond_width === undefined ? 1.5 : o.bond_width) *
          0.05;
        // The tube filter of vtk.js takes time quadratic in the number of
        // lines: a large lattice gets plain lines.
        if (scene.bonds.length > 5000) { bondRadius = 0; }
        finish(tubeActor(
          polyData(all, cells), bondRadius,
          hexToRgb(o.bond_color, [0.6, 0.6, 0.6]),
          o.bond_opacity === undefined ? 1.0 : o.bond_opacity));
      }

      if (o.show_dislocations !== false) {
        var last = scene.dislocations.length - 1;
        scene.dislocations.forEach(function (d, i) {
          var symbol = polylines([d.line].concat(d.tee));
          if (symbol) { finish(tubeActor(symbol, 0.18, d.color, 1.0)); }
          if (o.show_glide_planes !== false) {
            var cut = polylines(d.glide_plane || []);
            if (cut) {
              finish(tubeActor(cut, 0.07, d.color, i === last ? 1.0 : 0.5));
            }
          }
        });
      }

      if (o.axes !== false) {
        var b = scene.bounds;
        var origin = [b[0] - 2.0, b[2] - 2.0, b[4]];
        var length = 5.0;
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach(function (axis) {
          var end = add(origin, mul(axis, length));
          finish(tubeActor(polylines([[origin, end]]), 0.12, axis, 1.0));
        });
      }
    }

    var camera = renderer.getActiveCamera();
    if (o.fov > 0) { camera.setViewAngle(Math.min(Math.max(o.fov, 1), 120)); }
    if (!keepCamera || !this._hasCamera) {
      this.center = scene.center || [0, 0, 0];
      this.resetCamera();
      this._hasCamera = !scene.empty;
    } else {
      this.render();
    }
  };

  // -- the camera ---------------------------------------------------------------

  /* Looks down the OZ axis at the whole scene, OX to the right. */
  View3D.prototype.resetCamera = function () {
    if (!this.ready) { return; }
    var camera = this.renderer.getActiveCamera();
    var c = this.center;
    camera.setFocalPoint(c[0], c[1], c[2]);
    camera.setPosition(c[0], c[1], c[2] + 1.0);
    camera.setViewUp(0, 1, 0);
    this.renderer.resetCamera();
    var f = camera.getFocalPoint();
    this.center = [f[0], f[1], f[2]];
    // renderer.resetCamera() puts the view angle back to 30 deg: restore the
    // chosen one, at the distance that shows the same extent.
    var fov = this.options && this.options.fov > 0 ?
      Math.min(Math.max(this.options.fov, 1), 120) : 30;
    if (fov !== 30) {
      var d = camera.getDistance() * Math.sin(15 * DEG) /
        Math.sin(0.5 * fov * DEG);
      camera.setViewAngle(fov);
      camera.setPosition(f[0], f[1], f[2] + d);
    }
    this.baseDistance = camera.getDistance();
    this.render();
  };

  /* The frame of the camera, {right, up, back} (unit vectors). */
  View3D.prototype.getFrame = function () {
    var camera = this.renderer.getActiveCamera();
    var back = unit(sub(camera.getPosition(), camera.getFocalPoint()));
    var up = camera.getViewUp();
    up = unit(sub(up, mul(back, dot(up, back))));
    return {right: cross(up, back), up: up, back: back};
  };

  /*
   * Places the camera: `frame` = {right, up, back}; `x`, `y` -- the shift of
   * the model on the screen [A]; `distance` -- the magnification with respect
   * to the view that shows the whole scene.
   */
  View3D.prototype.setFrame = function (frame, x, y, distance) {
    if (!this.ready) { return; }
    var camera = this.renderer.getActiveCamera();
    var back = unit(frame.back);
    var up = unit(sub(frame.up, mul(back, dot(frame.up, back))));
    var right = cross(up, back);
    var focal = sub(sub(this.center, mul(right, x || 0)), mul(up, y || 0));
    var d = this.baseDistance / (distance > 0 ? distance : 1.0);
    var position = add(focal, mul(back, d));
    camera.setFocalPoint(focal[0], focal[1], focal[2]);
    camera.setPosition(position[0], position[1], position[2]);
    camera.setViewUp(up[0], up[1], up[2]);
    this.render();
  };

  /* The view as the six numbers of the side panel. */
  View3D.prototype.getParams = function () {
    if (!this.ready) { return null; }
    var camera = this.renderer.getActiveCamera();
    var frame = this.getFrame();
    var angles = anglesFromFrame(frame);
    var shift = sub(camera.getFocalPoint(), this.center);
    var d = camera.getDistance();
    return {
      theta: angles.theta, phi: angles.phi, psi: angles.psi,
      x: -dot(shift, frame.right), y: -dot(shift, frame.up),
      distance: d > 0 ? this.baseDistance / d : 1.0
    };
  };

  View3D.prototype.setParams = function (p) {
    this.setFrame(frameFromAngles(p.theta || 0, p.phi || 0, p.psi || 0),
                  p.x || 0, p.y || 0, p.distance > 0 ? p.distance : 1.0);
  };

  /*
   * Looks at the plane with the given normal, with `direction` pointing to
   * the right of the screen (Tools > Rotation by Miller indices).
   */
  View3D.prototype.lookAlong = function (direction, normal) {
    var back = unit(normal);
    var right = unit(sub(direction, mul(back, dot(direction, back))));
    if (norm(right) === 0) {
      right = unit(cross([0, 1, 0], back));
      if (norm(right) === 0) { right = [1, 0, 0]; }
    }
    this.setFrame({right: right, up: cross(back, right), back: back}, 0, 0,
                  1.0);
  };

  View3D.prototype.setPlaneZ = function (z) { this.planeZ = z; };

  /*
   * The point where the line of sight through the mouse position crosses the
   * plane z = planeZ, {x, y, z}; null if it does not (the plane seen edge-on,
   * or the crossing behind the viewer).
   */
  View3D.prototype.pick = function (clientX, clientY) {
    if (!this.ready || !this.scene || this.scene.empty) { return null; }
    var canvas = this.canvas || this.container.querySelector('canvas');
    if (!canvas) { return null; }
    var box = canvas.getBoundingClientRect();
    if (!box.width || !box.height) { return null; }
    var x = (clientX - box.left) * canvas.width / box.width;
    var y = (box.bottom - clientY) * canvas.height / box.height;
    var near, far;
    try {
      near = this.view.displayToWorld(x, y, 0.0, this.renderer);
      far = this.view.displayToWorld(x, y, 1.0, this.renderer);
    } catch (err) {
      return null;
    }
    if (!near || !far) { return null; }
    var ray = sub(far, near);
    if (Math.abs(ray[2]) < 1e-9 * (norm(ray) || 1.0)) { return null; }
    var t = (this.planeZ - near[2]) / ray[2];
    if (!isFinite(t) || t < 0) { return null; }
    var p = add(near, mul(ray, t));
    return {x: p[0], y: p[1], z: this.planeZ, inside: true};
  };

  ns.View3D = View3D;
})(typeof window !== 'undefined' ? window : this);
