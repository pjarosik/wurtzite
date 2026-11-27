/*
 * A desktop window around the editor: starts `python -m wurtzite.view` on a
 * free local port and shows it in a BrowserWindow.
 *
 *   cd wurtzite/view/electron && npm install && npm start
 *
 * Environment:
 *   WURTZITE_PYTHON  the Python interpreter to use (default: python3, or
 *                    python on Windows) -- the one wurtzite's dependencies
 *                    (numpy, scipy, matplotlib) are installed for
 *   WURTZITE_ARGS    extra arguments for the server, e.g. "--lattice 8x6x1"
 *
 * NOTE: written without being run (no node/Electron on the machine it was
 * developed on).
 */
'use strict';

const { app, BrowserWindow, dialog, shell } = require('electron');
const { spawn } = require('child_process');
const path = require('path');

// The repository root: the directory that holds the `wurtzite` package.
const ROOT = path.resolve(__dirname, '..', '..', '..');
const START_TIMEOUT = 60000;  // [ms]

let server = null;
let serverUrl = null;

function startServer() {
  return new Promise((resolve, reject) => {
    const python = process.env.WURTZITE_PYTHON ||
      (process.platform === 'win32' ? 'python' : 'python3');
    const extra = (process.env.WURTZITE_ARGS || '').split(/\s+/).filter(Boolean);
    const env = Object.assign({}, process.env, {
      PYTHONPATH: [ROOT, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
      PYTHONUNBUFFERED: '1',
      MPLBACKEND: 'Agg'
    });
    server = spawn(
      python, ['-m', 'wurtzite.view', '--port', '0', '--no-browser', ...extra],
      { cwd: ROOT, env, stdio: ['ignore', 'pipe', 'pipe'] });

    let output = '';
    let errors = '';
    let settled = false;
    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        reject(new Error('The server did not start in time.\n' + errors));
      }
    }, START_TIMEOUT);

    server.stdout.on('data', (chunk) => {
      output += chunk.toString();
      const match = /WURTZITE_VIEW_URL=(\S+)\s/.exec(output);
      if (match && !settled) {
        settled = true;
        clearTimeout(timer);
        resolve(match[1]);
      }
    });
    server.stderr.on('data', (chunk) => {
      errors = (errors + chunk.toString()).slice(-4000);
      process.stderr.write(chunk);
    });
    server.on('error', (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`Cannot run "${python}": ${err.message}`));
      }
    });
    server.on('exit', (code) => {
      server = null;
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`The server exited with code ${code}.\n${errors}`));
      }
    });
  });
}

function stopServer() {
  if (server) {
    server.kill();
    server = null;
  }
}

function createWindow() {
  const window = new BrowserWindow({
    width: 1280,
    height: 800,
    minWidth: 800,
    minHeight: 600,
    title: 'Visual Editor of Crystal Defects',
    autoHideMenuBar: true,  // the page has its own menu bar
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  });
  // The window shows the local editor only; other links go to the browser.
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//.test(url)) { shell.openExternal(url); }
    return { action: 'deny' };
  });
  window.webContents.on('will-navigate', (event, url) => {
    if (!url.startsWith(serverUrl)) { event.preventDefault(); }
  });
  window.loadURL(serverUrl);
}

app.whenReady().then(async () => {
  try {
    serverUrl = await startServer();
  } catch (err) {
    dialog.showErrorBox('Visual Editor of Crystal Defects', String(err.message || err));
    app.quit();
    return;
  }
  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) { createWindow(); }
  });
});

app.on('window-all-closed', () => { app.quit(); });
app.on('quit', stopServer);
process.on('exit', stopServer);
