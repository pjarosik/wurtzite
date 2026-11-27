/*
 * The editor: menus, dialogs and the two displays, over the JSON API of
 * wurtzite/view/server.py. No build step, no dependencies besides vtk.js
 * (loaded on demand, for the 3D display only).
 */
(function () {
  'use strict';

  // The UMD bundle of vtk.js. A copy put into static/vendor/vtk.js is used in
  // preference to the CDN (for working offline).
  var VTK_SOURCES = [
    {src: 'vendor/vtk.js'},
    {src: 'https://unpkg.com/vtk.js@32.14.0/vtk.js',
     integrity: 'sha384-XQ8zxlcz1ibE+kvkOOJ1V9YU59JWI6uYyK8tSiGAlX0Nmutnz6PsA1Dpn8sA2VJx',
     crossOrigin: 'anonymous'}
  ];
  var POLL_INTERVAL = 400;  // [ms], while a job is running

  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (key) {
      if (key === 'class') { node.className = attrs[key]; }
      else { node.setAttribute(key, attrs[key]); }
    });
    if (text !== undefined) { node.textContent = text; }
    return node;
  }
  function fmt(value, digits) {
    return Number(value).toFixed(digits === undefined ? 3 : digits);
  }

  var state = null;       // the last GET /api/state
  var mode = '2d';
  var view2d = null, view3d = null;
  var shown = {'2d': -1, '3d': -1};  // the revisions the displays show
  var shownLattice = null;           // to keep the 3D camera between updates
  var busy = false;
  var view3dError = '';              // why the 3D display is not available
  // Display settings that live in the browser only (3D).
  var local = {light: true, material: true, fov: 30};

  // -- the API ----------------------------------------------------------------

  async function api(method, path, body) {
    var options = {method: method, headers: {}};
    if (body !== undefined) {
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(body);
    }
    var response;
    try {
      response = await fetch(path, options);
    } catch (err) {
      throw new Error('The server does not answer (is it still running?).');
    }
    var data = null;
    try { data = await response.json(); } catch (err) { data = null; }
    if (!response.ok) {
      throw new Error((data && data.error) ||
                      ('Request failed: ' + response.status));
    }
    if (data === null) {
      throw new Error('The server sent an answer that cannot be read.');
    }
    return data;
  }

  function setStatus(text) { $('status').textContent = text; }

  // -- dialogs, after QuestionForm1/QuestionForm2/OneQuestion of vecds --------

  /*
   * Shows a form. `fields`: [{name, label, value, type, options, hint}],
   * type: text (default) | select | checkbox | color | file.
   * `submit(values)` may be async; if it throws, the message is shown and
   * the dialog stays open. Resolves to the values, or null if cancelled.
   */
  var dismissDialog = null;  // closes the dialog that is open, if any

  function askForm(config) {
    return new Promise(function (resolve) {
      var dialog = $('dialog');
      if (dismissDialog) { dismissDialog(); }
      dialog.textContent = '';
      dialog.appendChild(el('h2', {}, config.title));
      var form = el('form', {method: 'dialog'});
      if (config.description) {
        form.appendChild(el('p', {'class': 'description'}, config.description));
      }
      var grid = el('div', {'class': 'fields'});
      var inputs = {};
      (config.fields || []).forEach(function (f, i) {
        var id = 'field-' + i;
        var input;
        if (f.type === 'select') {
          input = el('select', {id: id});
          f.options.forEach(function (option) {
            var o = el('option', {value: option}, option);
            if (option === f.value) { o.selected = true; }
            input.appendChild(o);
          });
        } else if (f.type === 'checkbox') {
          input = el('input', {id: id, type: 'checkbox'});
          input.checked = !!f.value;
        } else if (f.type === 'color') {
          input = el('input', {id: id, type: 'color'});
          input.value = f.value || '#000000';
        } else if (f.type === 'file') {
          input = el('input', {id: id, type: 'file'});
          if (f.accept) { input.setAttribute('accept', f.accept); }
        } else {
          input = el('input', {id: id, type: 'text', autocomplete: 'off',
                               spellcheck: 'false'});
          input.value = f.value === undefined || f.value === null ?
            '' : String(f.value);
        }
        inputs[f.name] = {input: input, field: f};
        grid.appendChild(el('label', {'for': id}, f.label));
        grid.appendChild(input);
        if (f.hint) { grid.appendChild(el('div', {'class': 'hint-text'}, f.hint)); }
      });
      form.appendChild(grid);
      var error = el('p', {'class': 'error', role: 'alert'});
      form.appendChild(error);
      var buttons = el('menu');
      var ok = el('button', {type: 'submit'}, config.okLabel || 'OK');
      if (!config.noCancel) {
        var cancel = el('button', {type: 'button'}, 'Cancel');
        cancel.addEventListener('click', function () { finish(null); });
        buttons.appendChild(cancel);
      }
      buttons.appendChild(ok);
      form.appendChild(buttons);
      dialog.appendChild(form);

      var finished = false;
      function finish(result) {
        if (finished) { return; }
        finished = true;
        dismissDialog = null;
        dialog.removeEventListener('cancel', onCancel);
        if (dialog.open) { dialog.close(); }
        resolve(result);
      }
      function onCancel(e) {
        e.preventDefault();
        // Not while a submit is on its way: its outcome has to be handled.
        if (!ok.disabled) { finish(null); }
      }
      dialog.addEventListener('cancel', onCancel);
      dismissDialog = function () { finish(null); };

      form.addEventListener('submit', async function (e) {
        e.preventDefault();
        var values = {};
        Object.keys(inputs).forEach(function (name) {
          var item = inputs[name];
          if (item.field.type === 'checkbox') { values[name] = item.input.checked; }
          else if (item.field.type === 'file') { values[name] = item.input.files[0] || null; }
          else { values[name] = item.input.value.trim(); }
        });
        if (!config.submit) { finish(values); return; }
        ok.disabled = true;
        error.textContent = '';
        try {
          await config.submit(values);
          finish(values);
        } catch (err) {
          error.textContent = err.message || String(err);
          ok.disabled = false;
        }
      });

      if (dialog.showModal) { dialog.showModal(); }
      else { dialog.setAttribute('open', ''); }
      var first = form.querySelector('input:not([type=color]), select');
      if (first) { first.focus(); if (first.select) { first.select(); } }
    });
  }

  function message(title, text) {
    return askForm({title: title, description: text, noCancel: true});
  }

  function confirmBox(title, text) {
    return askForm({title: title, description: text, okLabel: 'Yes'})
      .then(function (values) { return values !== null; });
  }

  function reportError(err) {
    setStatus('PROBLEM: ' + (err.message || err));
    return message('PROBLEM', err.message || String(err));
  }

  function download(path) {
    var a = el('a', {href: path, download: ''});
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // -- state and displays -------------------------------------------------------

  function label(text) { return String(text).replace(/\$/g, ''); }

  function vectorText(v) {
    if (!v) { return ''; }
    return '[' + v.map(function (c) { return Number(c); }).join(' ') + ']';
  }

  function renderState() {
    var lattice = state.lattice;
    var info = 'WURTZITE ';
    if (lattice) {
      info += ' file: ' + lattice.name + '  ' + lattice.n_atoms + ' atoms, ' +
        lattice.n_bonds + ' bonds  ';
    } else {
      info += ' ----------  ';
    }
    info += ' Structure: ' + state.structure;
    $('info').textContent = info;

    var list = $('dislocations');
    list.textContent = '';
    if (!state.dislocations.length) {
      list.appendChild(el('li', {'class': 'empty'},
        lattice ? 'none — click in the lattice to insert one' : 'no lattice'));
    }
    state.dislocations.forEach(function (d) {
      var li = el('li');
      var swatch = el('span', {'class': 'swatch'});
      swatch.style.background = d.color;
      li.appendChild(swatch);
      li.appendChild(el('span', {}, label(d.label) + '  b = ' +
        (d.b ? vectorText(d.b) : '?')));
      var details = '(' + fmt(d.position[0]) + ', ' + fmt(d.position[1]) + ')';
      if (d.merged_with !== null && d.merged_with !== undefined &&
          state.dislocations[d.merged_with]) {
        details += ' in the core of ' +
          label(state.dislocations[d.merged_with].label);
      }
      li.appendChild(el('span', {'class': 'details'}, details));
      list.appendChild(li);
    });
    $('btn-add').disabled = busy || !lattice;
    $('btn-move').disabled = busy || !state.can_move;
    $('btn-undo').disabled = busy || !state.can_undo;
    if (document.activeElement !== $('dock-plane')) {
      $('dock-plane').value = fmt(state.plane_z);
    }
    $('hint').textContent = mode === '3d' && view3dError ? view3dError :
      (lattice ? '' :
        'No lattice. Use Tools > Generate lattice, or File > Open atoms.');
    buildMenus();
  }

  function options3d() {
    var o = {};
    Object.keys(state.display).forEach(function (k) { o[k] = state.display[k]; });
    o.light = local.light;
    o.material = local.material;
    o.fov = local.fov;
    return o;
  }

  function loadScript(source) {
    return new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = source.src;
      if (source.integrity) { s.integrity = source.integrity; }
      if (source.crossOrigin) { s.crossOrigin = source.crossOrigin; }
      s.onload = function () { resolve(); };
      s.onerror = function () { s.remove(); reject(new Error('cannot load ' + source.src)); };
      document.head.appendChild(s);
    });
  }

  var vtkLoading = null;
  function loadVtk() {
    if (!vtkLoading) {
      vtkLoading = (async function () {
        for (var i = 0; i < VTK_SOURCES.length; i++) {
          if (WztView.View3D.available()) { return true; }
          try { await loadScript(VTK_SOURCES[i]); } catch (err) { /* next */ }
        }
        return WztView.View3D.available();
      })();
    }
    return vtkLoading;
  }

  async function ensureView3d() {
    if (view3d && view3d.ready) { return true; }
    setStatus('Loading vtk.js…');
    var ok = await loadVtk();
    if (ok && !view3d) {
      view3d = new WztView.View3D($('view3d'), {
        onClick: function (p, e) { onPick(p, e); },
        onHover: showCoordinates,
        onViewChange: syncDock
      });
    }
    if (!ok || !view3d.ready) {
      view3dError =
        'The 3D display needs vtk.js, which could not be ' +
        (ok ? 'started (' + view3d.error + '; is WebGL available?).' :
          'loaded from the network (offline?). Put a copy into ' +
          'wurtzite/view/static/vendor/vtk.js to work without it.') +
        ' The 2D display works without it.';
      $('hint').textContent = view3dError;
      setStatus('3D display not available.');
      return false;
    }
    view3dError = '';
    setStatus('Ready');
    return true;
  }

  async function refreshView(force) {
    if (!state) { return; }
    if (mode === '2d') {
      if (force || shown['2d'] !== state.revision) {
        var view = await api('GET', '/api/view2d?format=svg');
        view2d.setImage(view);
        shown['2d'] = view.revision;
      }
    } else {
      if (!(await ensureView3d())) { return; }
      view3d.resize();
      if (force || shown['3d'] !== state.revision) {
        var scene = await api('GET', '/api/scene');
        var key = state.lattice ?
          state.lattice.name + '/' + state.lattice.n_atoms : null;
        view3d.setScene(scene, options3d(), key !== null && key === shownLattice);
        shownLattice = key;
        shown['3d'] = scene.revision;
      }
    }
    syncDock();
  }

  /* refresh() for places with nobody to catch its failure. */
  function refreshSafe(force) {
    return refresh(force).catch(reportError);
  }

  async function refresh(force) {
    state = await api('GET', '/api/state');
    renderState();
    await refreshView(force);
    if (state.job && state.job.status === 'running' && !busy) { watchJob(); }
  }

  async function setMode(newMode) {
    mode = newMode;
    $('mode-2d').classList.toggle('active', mode === '2d');
    $('mode-3d').classList.toggle('active', mode === '3d');
    $('view2d').hidden = mode !== '2d';
    $('view3d').hidden = mode !== '3d';
    ['dock-theta', 'dock-phi', 'dock-psi'].forEach(function (id) {
      $(id).disabled = mode === '2d';
    });
    if (state) { renderState(); }
    try { await refreshView(false); } catch (err) { reportError(err); }
  }

  // -- the dock: the six numbers of the view, as in vecds ----------------------

  function syncDock() {
    var p;
    if (mode === '2d') {
      p = view2d.getParams();
      p = {theta: 0, phi: 0, psi: 0, x: p.x, y: p.y, distance: p.zoom};
    } else {
      p = view3d && view3d.ready ? view3d.getParams() : null;
    }
    if (!p) { return; }
    var values = {'dock-theta': p.theta, 'dock-phi': p.phi, 'dock-psi': p.psi,
                  'dock-x': p.x, 'dock-y': p.y, 'dock-distance': p.distance};
    Object.keys(values).forEach(function (id) {
      if (document.activeElement !== $(id)) { $(id).value = fmt(values[id]); }
    });
  }

  function applyDock() {
    function number(id, fallback) {
      var v = parseFloat($(id).value.replace(',', '.'));
      return isFinite(v) ? v : fallback;
    }
    var p = {theta: number('dock-theta', 0), phi: number('dock-phi', 0),
             psi: number('dock-psi', 0), x: number('dock-x', 0),
             y: number('dock-y', 0), distance: number('dock-distance', 1)};
    if (mode === '2d') {
      view2d.setParams({x: p.x, y: p.y, zoom: p.distance});
    } else if (view3d && view3d.ready) {
      view3d.setParams(p);
    }
    syncDock();
  }

  function resetView() {
    if (mode === '2d') { view2d.reset(); }
    else if (view3d && view3d.ready) { view3d.resetCamera(); }
    syncDock();
  }

  // -- jobs -----------------------------------------------------------------------

  function setBusy(value) {
    busy = value;
    $('progress').hidden = !value;
    if (state) { renderState(); }
  }

  function showJob(job) {
    var text = job.title + ' … ' + (job.message || '') + '  (' +
      fmt(job.elapsed, 0) + ' s)';
    setStatus(text);
    var bar = $('progress');
    if (job.progress === null || job.progress === undefined) {
      bar.removeAttribute('value');
    } else {
      bar.value = job.progress;
    }
  }

  /* Polls the running job until it ends, then refreshes the displays. */
  async function watchJob() {
    if (busy) { return; }
    setBusy(true);
    var job = null;
    try {
      for (;;) {
        job = (await api('GET', '/api/job')).job;
        if (!job || job.status !== 'running') { break; }
        showJob(job);
        await new Promise(function (r) { setTimeout(r, POLL_INTERVAL); });
      }
    } catch (err) {
      setBusy(false);
      reportError(err);
      return;
    }
    setBusy(false);
    try { await refresh(true); } catch (err) { reportError(err); return; }
    if (!job) { return; }
    if (job.status === 'error') {
      reportError(new Error(job.title + ' failed.\n' + job.error));
      return;
    }
    setStatus(job.title + ': done in ' + fmt(job.elapsed, 1) + ' s');
    if (job.warnings && job.warnings.length) {
      message(job.title, job.warnings.join('\n\n'));
    }
  }

  // -- actions --------------------------------------------------------------------

  function requireLattice() {
    if (state && state.lattice) { return true; }
    message('PROBLEM', 'There is no lattice: generate one first ' +
            '(Tools > Generate lattice).');
    return false;
  }

  function showCoordinates(p) {
    $('coords').textContent = p ?
      'x = ' + fmt(p.x) + '  y = ' + fmt(p.y) + '  z = ' +
      fmt(state ? state.plane_z : 0) + ' Å' : '';
  }

  /* A click in a display: the form of a new dislocation at that point. */
  function onPick(p, e) {
    if (!p) {
      if (mode === '3d' && state && state.lattice) {
        setStatus('The line of sight does not cross the plane z = ' +
                  fmt(state.plane_z) + ' there.');
      }
      return;
    }
    if (!state || !state.lattice || busy) { return; }
    if (mode === '2d' && !p.inside) { return; }
    api('POST', '/api/pick', {x: p.x, y: p.y}).then(function (r) {
      setStatus('point (' + fmt(r.x) + ', ' + fmt(r.y) + ', ' + fmt(r.z) +
        ')   nearest atom ' + r.atom.index + ' - ' + r.atom.symbol + ' at { ' +
        r.atom.position.map(function (c) { return fmt(c, 4); }).join(', ') + ' }');
    }).catch(function () {});
    dislocationForm(p.x, p.y, state.plane_z);
  }

  var lastBurgers = '1 0 0', lastPlane = '0 0 1';

  function dislocationForm(x, y, z) {
    if (!requireLattice() || busy) { return; }
    var next = state.next_dislocation;
    function coordinate(v) {
      return v === undefined || v === null ? '' : fmt(v, 4);
    }
    askForm({
      title: 'Dislocation',
      description: 'The dislocation is inserted at once; one put closer than ' +
        state.solver.epsilon + ' Å to an existing core goes into that core.',
      fields: [
        {name: 'label', label: 'Name', value: next.label},
        {name: 'b', label: 'Burger\'s vector [hkl]', value: lastBurgers,
         hint: 'Miller indices, e.g. 1 0 0 or [-1 -1 0]'},
        {name: 'plane', label: 'Plane (uvw)', value: lastPlane},
        {name: 'x', label: 'point X', value: coordinate(x)},
        {name: 'y', label: 'point Y', value: coordinate(y)},
        {name: 'z', label: 'point Z', value: coordinate(z === undefined ? state.plane_z : z)},
        {name: 'color', label: 'Colour', type: 'color', value: next.color},
        {name: 'glide_plane_b', label: 'Glide plane [hkl]', value: '',
         hint: 'optional: cut along the glide plane of this direction instead of that of b'},
        {name: 'method', label: 'Method', type: 'select',
         options: state.solver_methods, value: state.solver.method}
      ],
      okLabel: 'Insert',
      submit: async function (v) {
        if (v.x === '' || v.y === '' || v.z === '') {
          throw new Error('Give the point X, Y and Z (or click in the lattice).');
        }
        await api('POST', '/api/dislocations', {
          label: v.label, b: v.b, plane: v.plane, position: [v.x, v.y, v.z],
          color: v.color, glide_plane_b: v.glide_plane_b,
          solver: {method: v.method}});
        lastBurgers = v.b;
        lastPlane = v.plane;
      }
    }).then(function (values) { if (values) { watchJob(); } });
  }

  function moveForm() {
    if (!requireLattice() || busy) { return; }
    if (!state.can_move) {
      message('PROBLEM', 'Only the dislocation inserted last in this ' +
              'session can be moved.');
      return;
    }
    var d = state.dislocations[state.dislocations.length - 1];
    askForm({
      title: 'Move dislocation',
      description: label(d.label) + ' stands at (' + fmt(d.position[0]) + ', ' +
        fmt(d.position[1]) + ').\nGive the distance along its glide line, or ' +
        'the target point. A target off the glide line is a climb: the ' +
        'lattice does not close then (a warning is shown).',
      fields: [
        {name: 'cells', label: 'Distance [Burgers vectors]', value: '1',
         hint: 'negative: against b'},
        {name: 'x', label: 'or target X', value: ''},
        {name: 'y', label: 'target Y', value: ''}
      ],
      okLabel: 'Move',
      submit: async function (v) {
        var body;
        if (v.x !== '' || v.y !== '') {
          if (v.x === '' || v.y === '') {
            throw new Error('Give both target X and target Y.');
          }
          body = {position: [v.x, v.y]};
        } else {
          body = {cells: v.cells};
        }
        await api('POST', '/api/move', body);
      }
    }).then(function (values) { if (values) { watchJob(); } });
  }

  /* Resolves to true if the request went through. */
  async function post(path, body) {
    try {
      state = await api('POST', path, body || {});
      renderState();
      await refreshView(false);
      return true;
    } catch (err) {
      reportError(err);
      return false;
    }
  }

  function undo() {
    if (busy) { return; }
    post('/api/undo').then(function (ok) { if (ok) { setStatus('Undone.'); } });
  }

  function generateForm() {
    if (busy) { return; }
    askForm({
      title: 'Generated structure definition',
      description: 'Number of unit cells along X, Y and Z.\n' +
        'Cell nr.(0, 0, 0) is at coordinates (0, 0, 0).',
      fields: [
        {name: 'name', label: 'Lattice name', value: 'generated'},
        {name: 'cell', label: 'Structure', type: 'select',
         options: state.cells, value: state.structure},
        {name: 'nx', label: 'X cells', value: '8'},
        {name: 'ny', label: 'Y cells', value: '6'},
        {name: 'nz', label: 'Z cells', value: '1'},
        {name: 'bonds', label: 'Create bonds', type: 'checkbox', value: true}
      ],
      submit: async function (v) {
        await api('POST', '/api/lattice', {
          name: v.name, cell: v.cell, dimensions: [v.nx, v.ny, v.nz],
          bonds: v.bonds});
      }
    }).then(function (values) { if (values) { shownLattice = null; watchJob(); } });
  }

  function chooseStructure() {
    askForm({
      title: 'Choose structure',
      fields: [{name: 'cell', label: 'structure:', type: 'select',
                options: state.cells, value: state.structure}],
      submit: function (v) { return api('POST', '/api/structure', {cell: v.cell}); }
    }).then(function (values) { if (values) { refreshSafe(false); } });
  }

  function openAtoms() {
    if (busy) { return; }
    askForm({
      title: 'Select atoms',
      description: 'An .xyz file is read in the current structure (' +
        state.structure + '); a session (.json) saved here comes with its ' +
        'dislocations.' + (state.lattice ? '\nThe current lattice is closed.' : ''),
      fields: [{name: 'file', label: 'File', type: 'file',
                accept: '.xyz,.json'}],
      okLabel: 'Open',
      submit: async function (v) {
        if (!v.file) { throw new Error('Choose a file.'); }
        var text = await v.file.text();
        var format = /\.json$/i.test(v.file.name) ? 'session' : 'xyz';
        await api('POST', '/api/open', {
          content: text, format: format,
          name: v.file.name.replace(/\.(xyz|wzt\.json|json)$/i, '')});
      }
    }).then(function (values) {
      if (values) { shownLattice = null; refreshSafe(true); setStatus('Opened.'); }
    });
  }

  function closeAtoms() {
    if (busy || !state.lattice) { return; }
    confirmBox('WARNING', 'You have opened ' + state.lattice.name +
               '. Do you want to close it?').then(function (yes) {
      if (yes) { shownLattice = null; post('/api/close'); }
    });
  }

  function saveAtoms() {
    if (!requireLattice()) { return; }
    askForm({
      title: 'Save atoms',
      fields: [{name: 'format', label: 'Format', type: 'select', value: 'xyz',
                options: ['xyz', 'mol2', 'session (.json, with dislocations)']}],
      okLabel: 'Save'
    }).then(function (v) {
      if (!v) { return; }
      if (v.format.indexOf('session') === 0) { download('/api/export/session'); }
      else { download('/api/export/lattice?format=' + v.format); }
    });
  }

  function saveFigure() {
    if (!requireLattice()) { return; }
    askForm({
      title: 'Save 2D figure',
      fields: [{name: 'format', label: 'Format', type: 'select', value: 'svg',
                options: ['svg', 'pdf', 'png']}],
      okLabel: 'Save'
    }).then(function (v) {
      if (v) { download('/api/export/figure?format=' + v.format); }
    });
  }

  function displaySetting(title, fields) {
    askForm({
      title: title,
      fields: fields.map(function (f) {
        return {name: f.key, label: f.label, type: f.type,
                value: state.display[f.key]};
      }),
      submit: function (v) { return api('POST', '/api/display', v); }
    }).then(function (values) { if (values) { refreshSafe(false); } });
  }

  function toggleDisplay(key) {
    var body = {};
    body[key] = !state.display[key];
    post('/api/display', body);
  }

  function toggleLocal(key) {
    local[key] = !local[key];
    buildMenus();
    if (mode === '3d') { refreshView(true).catch(reportError); }
  }

  function fieldOfView() {
    askForm({
      title: 'Field of view',
      description: 'Camera angle of the 3D display [deg].',
      fields: [{name: 'fov', label: 'Field of view', value: fmt(local.fov)}]
    }).then(function (v) {
      if (!v) { return; }
      var f = parseFloat(v.fov);
      if (isFinite(f)) {
        local.fov = Math.min(Math.max(f, 1), 120);
        if (mode === '3d') { refreshView(true).catch(reportError); }
      }
    });
  }

  function millerRotation() {
    if (mode !== '3d') {
      message('Rotation parameters', 'The rotation by Miller indices applies ' +
              'to the 3D display; switch to 3D first.');
      return;
    }
    askForm({
      title: 'Rotation parameters',
      description: 'Miller indices: the direction [hkl] is laid along the ' +
        'screen\'s X, the plane (uvw) faces the viewer.',
      fields: [{name: 'direction', label: '[hkl]', value: lastBurgers},
               {name: 'plane', label: '(uvw)', value: lastPlane}],
      submit: async function (v) {
        var r = await api('POST', '/api/miller', v);
        if (view3d && view3d.ready) { view3d.lookAlong(r.direction, r.normal); }
        lastBurgers = v.direction;
        lastPlane = v.plane;
      }
    }).then(function () { syncDock(); });
  }

  function moveAtoms() {
    if (!requireLattice() || busy) { return; }
    askForm({
      title: 'Move atoms',
      description: 'Vector coordinates:',
      fields: [{name: 'x', label: 'X', value: '0'},
               {name: 'y', label: 'Y', value: '0'},
               {name: 'z', label: 'Z', value: '0'}],
      submit: function (v) {
        return api('POST', '/api/translate', {vector: [v.x, v.y, v.z]});
      }
    }).then(function (values) { if (values) { shownLattice = null; refreshSafe(true); } });
  }

  function solverSettings() {
    var s = state.solver;
    askForm({
      title: 'Edit settings',
      description: 'Settings of the insertion (wurtzite.dislocations.displace2).',
      fields: [
        {name: 'epsilon', label: 'Same-core distance ε [Å]', value: s.epsilon},
        {name: 'method', label: 'Method', type: 'select',
         options: state.solver_methods, value: s.method},
        {name: 'n_iters', label: 'Iterations', value: s.n_iters},
        {name: 'tol', label: 'Tolerance [Å]', value: s.tol},
        {name: 'alpha', label: 'Relaxation α', value: s.alpha},
        {name: 'n_points', label: 'Integration points', value: s.n_points},
        {name: 'bond_tolerance', label: 'Bond tolerance [Å]', value: s.bond_tolerance}
      ],
      submit: function (v) { return api('POST', '/api/solver', v); }
    }).then(function (values) { if (values) { refreshSafe(false); } });
  }

  function about() {
    message('About',
      'Visual Editor of Crystal Defects\n\n' +
      'A web front end of the wurtzite library (wurtzite.view), laid out ' +
      'after the vecds application.\n\n' +
      'Click in the lattice (2D or 3D) to insert a dislocation at that ' +
      'point of the current plane. Drag to move the view, use the wheel to zoom.');
  }

  function aboutVtk() {
    message('About vtk.js',
      'The 3D display is drawn with vtk.js (Kitware), loaded from ' +
      VTK_SOURCES[VTK_SOURCES.length - 1].src + '\n\n' +
      (WztView.View3D.available() ? 'vtk.js is loaded.' :
        'vtk.js is not loaded (it is fetched when the 3D display is first shown).'));
  }

  // -- menus, after MainWindow::createMenus() of vecds -------------------------

  var NO_BACKEND = 'Not available: the wurtzite library has no counterpart of this vecds feature.';

  function menuDefinition() {
    var d = state ? state.display : {};
    var hasLattice = !!(state && state.lattice);
    var idle = !busy;
    return [
      {label: 'File', items: [
        {label: 'Structure definition', items: [
          {label: 'Choose structure', action: chooseStructure, enabled: idle},
          '-',
          {label: 'Edit structures', disabled: NO_BACKEND}
        ]},
        '-',
        {label: 'Open atoms', action: openAtoms, enabled: idle},
        {label: 'Close atoms', action: closeAtoms, enabled: idle && hasLattice},
        '-',
        {label: 'Open HRTEM image', disabled: NO_BACKEND},
        {label: 'Close image', disabled: NO_BACKEND},
        '-',
        {label: 'Import external FE data', disabled: NO_BACKEND},
        {label: 'Computes external FE data', disabled: NO_BACKEND},
        {label: 'Show FE results', disabled: NO_BACKEND},
        {label: 'Close FE', disabled: NO_BACKEND},
        '-',
        {label: 'Save atoms', action: saveAtoms, enabled: hasLattice},
        {label: 'Save 2D figure', action: saveFigure, enabled: hasLattice}
      ]},
      {label: 'Display', items: [
        {label: '2D view', checked: mode === '2d', action: function () { setMode('2d'); }},
        {label: '3D view', checked: mode === '3d', action: function () { setMode('3d'); }},
        '-',
        {label: 'Reset', action: resetView},
        {label: 'Field of view', action: fieldOfView},
        {label: 'Bacground', action: function () {
          displaySetting('Background', [{key: 'background', label: 'Colour', type: 'color'}]);
        }},
        {label: 'Turn on numbers', checked: !!d.numbers,
         action: function () { toggleDisplay('numbers'); }},
        {label: 'Turn on light', checked: local.light,
         action: function () { toggleLocal('light'); }},
        {label: 'Turn on material properties', checked: local.material,
         action: function () { toggleLocal('material'); }},
        {label: 'Axis', checked: !!d.axes,
         action: function () { toggleDisplay('axes'); }},
        {label: 'Turn on showing points', checked: !!d.show_dislocations,
         action: function () { toggleDisplay('show_dislocations'); }},
        {label: 'Atoms', action: function () {
          displaySetting('Atoms', [{key: 'atom_scale', label: 'Radius'},
                                   {key: 'atom_opacity', label: 'Opacity'}]);
        }},
        {label: 'Vectors', disabled: 'Not implemented in vecds either.'},
        {label: 'Size of numbers', action: function () {
          displaySetting('Size of numbers', [{key: 'number_size', label: 'Size'}]);
        }},
        {label: 'Size of bonds', action: function () {
          displaySetting('Size of bonds', [{key: 'bond_width', label: 'Size'}]);
        }},
        {label: 'Color of bonds', action: function () {
          displaySetting('Color of bonds', [{key: 'bond_color', label: 'Colour', type: 'color'}]);
        }},
        {label: 'Visibility', action: function () {
          displaySetting('Opacity', [{key: 'atom_opacity', label: 'Atoms'},
                                     {key: 'bond_opacity', label: 'Bonds'}]);
        }}
      ]},
      {label: 'Tools', items: [
        {label: 'Generate lattice', action: generateForm, enabled: idle},
        {label: 'Rotation by Miller indices', action: millerRotation},
        {label: 'Input single dislocation', enabled: idle && hasLattice,
         action: function () { dislocationForm(); }},
        {label: 'Calculate displacement field for dislocations',
         disabled: 'Done as part of the insertion (displace2).'},
        {label: 'Add displacement field to coordinates',
         disabled: 'Done as part of the insertion (displace2).'},
        {label: 'Move last dislocation', action: moveForm,
         enabled: idle && !!(state && state.can_move)},
        {label: 'Undo last operation', action: undo,
         enabled: idle && !!(state && state.can_undo)},
        '-',
        {label: 'Mark atoms', items: [
          {label: 'Plane defined by Miller indices', disabled: NO_BACKEND},
          {label: 'Rectangular box', disabled: NO_BACKEND},
          {label: 'Hexagonal box', disabled: NO_BACKEND},
          {label: 'Romboidal box', disabled: NO_BACKEND},
          {label: 'Cylinder', disabled: NO_BACKEND}
        ]},
        {label: 'Toggle marked atoms', disabled: NO_BACKEND},
        {label: 'Move atoms', action: moveAtoms, enabled: idle && hasLattice}
      ]},
      {label: 'Settings', items: [
        {label: 'choose settings', disabled: NO_BACKEND},
        {label: 'Edit settings', action: solverSettings}
      ]},
      {label: 'Help', items: [
        {label: 'About', action: about},
        {label: 'About Qt', disabled: 'This front end does not use Qt.'},
        {label: 'About vtk.js', action: aboutVtk}
      ]}
    ];
  }

  function closeMenus() {
    Array.prototype.forEach.call(
      document.querySelectorAll('.menu.open'),
      function (m) { m.classList.remove('open'); });
  }

  function buildItems(items) {
    var ul = el('ul', {role: 'menu'});
    items.forEach(function (item) {
      if (item === '-') {
        ul.appendChild(el('li', {'class': 'separator', role: 'separator'}));
        return;
      }
      var li = el('li', {role: 'none'});
      var button = el('button', {type: 'button', role: 'menuitem'});
      button.appendChild(el('span', {'class': 'check'},
                            item.checked ? '✓' : ''));
      button.appendChild(el('span', {}, item.label));
      li.appendChild(button);
      if (item.items) {
        button.appendChild(el('span', {'class': 'arrow'}, '▸'));
        li.appendChild(buildItems(item.items));
      } else if (item.disabled || item.enabled === false || !item.action) {
        button.disabled = true;
        if (item.disabled) { button.title = item.disabled; }
      } else {
        button.addEventListener('click', function () {
          closeMenus();
          item.action();
        });
      }
      ul.appendChild(li);
    });
    return ul;
  }

  function buildMenus() {
    var bar = $('menubar');
    var open = -1;
    Array.prototype.forEach.call(bar.children, function (m, i) {
      if (m.classList.contains('open')) { open = i; }
    });
    bar.textContent = '';
    menuDefinition().forEach(function (menu, i) {
      var div = el('div', {'class': 'menu' + (i === open ? ' open' : '')});
      var button = el('button', {type: 'button', 'aria-haspopup': 'true'},
                      menu.label);
      button.addEventListener('click', function (e) {
        e.stopPropagation();
        var wasOpen = div.classList.contains('open');
        closeMenus();
        if (!wasOpen) { div.classList.add('open'); }
      });
      button.addEventListener('mouseenter', function () {
        if (document.querySelector('.menu.open') &&
            !div.classList.contains('open')) {
          closeMenus();
          div.classList.add('open');
        }
      });
      div.appendChild(button);
      div.appendChild(buildItems(menu.items));
      bar.appendChild(div);
    });
  }

  // -- start --------------------------------------------------------------------

  function start() {
    view2d = new WztView.View2D($('view2d'), {
      onClick: function (p, e) { onPick(p, e); },
      onHover: showCoordinates,
      onViewChange: syncDock
    });
    buildMenus();
    document.addEventListener('click', function (e) {
      if (!e.target.closest || !e.target.closest('.menu')) { closeMenus(); }
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') { closeMenus(); }
    });
    $('mode-2d').addEventListener('click', function () { setMode('2d'); });
    $('mode-3d').addEventListener('click', function () { setMode('3d'); });
    ['dock-theta', 'dock-phi', 'dock-psi', 'dock-x', 'dock-y',
     'dock-distance'].forEach(function (id) {
      $(id).addEventListener('change', applyDock);
    });
    $('dock-plane').addEventListener('change', function () {
      post('/api/plane', {z: $('dock-plane').value.replace(',', '.')})
        .then(function () { $('dock-plane').value = fmt(state.plane_z); });
    });
    $('btn-add').addEventListener('click', function () { dislocationForm(); });
    $('btn-move').addEventListener('click', moveForm);
    $('btn-undo').addEventListener('click', undo);
    setMode('2d').then(function () { return refresh(true); })
      .catch(reportError);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', start);
  } else {
    start();
  }
})();
