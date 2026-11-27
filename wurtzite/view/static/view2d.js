/*
 * The 2D display of the lattice: a picture rendered by matplotlib on the
 * Python side (wurtzite/view/render2d.py), shown in an <img> that can be
 * panned and zoomed, with the mouse position read back in lattice
 * coordinates.
 *
 * A classic script (no modules, no dependencies), so that the very same file
 * can be inlined into a Jupyter output cell (wurtzite/view/embed.py).
 *
 * The picture comes with `transform` = {x0, dx, y0, dy, axes}: a point at the
 * fractions (u, v) of the width and height of the picture, counted from its
 * top-left corner, is the lattice point (x0 + u*dx, y0 + v*dy).
 */
(function (global) {
  'use strict';
  var ns = global.WztView = global.WztView || {};

  // A press and release closer than this [px] is a click, not a drag.
  var CLICK_TOLERANCE = 4;

  function View2D(container, callbacks) {
    var self = this;
    this.container = container;
    this.callbacks = callbacks || {};
    this.transform = null;
    this.aspect = 1.0;
    this.zoom = 1.0;
    this.panX = 0.0;  // of the centre of the picture [CSS px]
    this.panY = 0.0;
    this.press = null;

    // The picture is positioned inside the container, so the container must
    // be positioned itself -- but only if the page has not done it already:
    // overriding `position: absolute; inset: 0` (the editor's .view) with
    // `relative` would collapse the container to zero height.
    if (global.getComputedStyle &&
        global.getComputedStyle(container).position === 'static') {
      container.style.position = 'relative';
    }
    container.style.overflow = 'hidden';
    container.style.touchAction = 'none';
    var img = this.img = document.createElement('img');
    img.alt = 'lattice';
    img.draggable = false;
    img.style.position = 'absolute';
    img.style.userSelect = 'none';
    img.style.maxWidth = 'none';
    img.style.display = 'none';
    img.addEventListener('load', function () { self.layout(); });
    container.appendChild(img);

    container.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) { return; }
      self.press = {x: e.clientX, y: e.clientY, panX: self.panX,
                    panY: self.panY, dragged: false};
      if (container.setPointerCapture) {
        try { container.setPointerCapture(e.pointerId); } catch (err) {}
      }
    });
    container.addEventListener('pointermove', function (e) {
      var p = self.press;
      if (p) {
        var dx = e.clientX - p.x, dy = e.clientY - p.y;
        if (!p.dragged && Math.abs(dx) + Math.abs(dy) > CLICK_TOLERANCE) {
          p.dragged = true;
        }
        if (p.dragged) {
          self.panX = p.panX + dx;
          self.panY = p.panY + dy;
          self.layout();
        }
      }
      if (self.callbacks.onHover) {
        self.callbacks.onHover(self.toLattice(e.clientX, e.clientY));
      }
    });
    container.addEventListener('pointerup', function (e) {
      var p = self.press;
      self.press = null;
      if (!p) { return; }
      if (p.dragged) {
        if (self.callbacks.onViewChange) { self.callbacks.onViewChange(); }
        return;
      }
      var point = self.toLattice(e.clientX, e.clientY);
      if (point && self.callbacks.onClick) {
        self.callbacks.onClick(point, e);
      }
    });
    container.addEventListener('pointercancel', function () {
      self.press = null;
    });
    container.addEventListener('wheel', function (e) {
      if (!self.transform) { return; }
      e.preventDefault();
      var box = container.getBoundingClientRect();
      var factor = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
      self.zoomAt(factor, e.clientX - box.left, e.clientY - box.top);
      if (self.callbacks.onViewChange) { self.callbacks.onViewChange(); }
    }, {passive: false});
    if (global.ResizeObserver) {
      new global.ResizeObserver(function () { self.layout(); })
        .observe(container);
    } else {
      global.addEventListener('resize', function () { self.layout(); });
    }
  }

  /* `view`: what GET /api/view2d returns (render2d.render_view). */
  View2D.prototype.setImage = function (view) {
    this.transform = view.transform || null;
    this.aspect = view.aspect || 1.0;
    this.img.style.display = view.empty ? 'none' : 'block';
    this.img.src = view.image;
    this.layout();
  };

  /* The size of the picture at zoom 1: the largest that fits. */
  View2D.prototype.baseSize = function () {
    var cw = this.container.clientWidth, ch = this.container.clientHeight;
    var w = cw, h = cw / this.aspect;
    if (h > ch) { h = ch; w = ch * this.aspect; }
    return {w: w, h: h, cw: cw, ch: ch};
  };

  View2D.prototype.layout = function () {
    var b = this.baseSize();
    if (!b.cw || !b.ch) { return; }
    var w = b.w * this.zoom, h = b.h * this.zoom;
    var s = this.img.style;
    s.width = w + 'px';
    s.height = h + 'px';
    s.left = ((b.cw - w) / 2 + this.panX) + 'px';
    s.top = ((b.ch - h) / 2 + this.panY) + 'px';
  };

  /* Zooms by `factor`, keeping the point (px, py) of the container fixed. */
  View2D.prototype.zoomAt = function (factor, px, py) {
    var b = this.baseSize();
    var zoom = Math.min(Math.max(this.zoom * factor, 0.1), 80.0);
    factor = zoom / this.zoom;
    var cx = b.cw / 2, cy = b.ch / 2;
    this.panX = px - (px - cx - this.panX) * factor - cx;
    this.panY = py - (py - cy - this.panY) * factor - cy;
    this.zoom = zoom;
    this.layout();
  };

  View2D.prototype.reset = function () {
    this.zoom = 1.0;
    this.panX = 0.0;
    this.panY = 0.0;
    this.layout();
  };

  /*
   * A position of the mouse (clientX, clientY) -> the lattice point
   * {x, y, inside}; `inside` tells whether it lies within the axes. null if
   * nothing is displayed.
   */
  View2D.prototype.toLattice = function (clientX, clientY) {
    var t = this.transform;
    if (!t) { return null; }
    var r = this.img.getBoundingClientRect();
    if (!r.width || !r.height) { return null; }
    var u = (clientX - r.left) / r.width;
    var v = (clientY - r.top) / r.height;
    return {
      x: t.x0 + u * t.dx,
      y: t.y0 + v * t.dy,
      inside: u >= t.axes[0] && u <= t.axes[2] &&
              v >= t.axes[1] && v <= t.axes[3]
    };
  };

  /* CSS pixels per Angstroem at the current zoom. */
  View2D.prototype.pixelsPerAngstrom = function () {
    var t = this.transform, b = this.baseSize();
    if (!t || !b.w) { return 1.0; }
    return b.w * this.zoom / Math.abs(t.dx);
  };

  /* The view as {x, y, zoom}: the shift of the picture [A] and the zoom. */
  View2D.prototype.getParams = function () {
    var k = this.pixelsPerAngstrom();
    return {x: this.panX / k, y: -this.panY / k, zoom: this.zoom};
  };

  View2D.prototype.setParams = function (p) {
    if (isFinite(p.zoom) && p.zoom > 0) {
      this.zoom = Math.min(Math.max(p.zoom, 0.1), 80.0);
    }
    var k = this.pixelsPerAngstrom();
    if (isFinite(p.x)) { this.panX = p.x * k; }
    if (isFinite(p.y)) { this.panY = -p.y * k; }
    this.layout();
  };

  ns.View2D = View2D;
})(typeof window !== 'undefined' ? window : this);
