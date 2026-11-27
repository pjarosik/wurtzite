"""
Visual editor of crystal defects: a web-based GUI for inserting dislocations
into a lattice, laid out after the vecds application.

- `python -m wurtzite.view` -- the editor, in a browser (see README.md here;
  `electron/` wraps the same thing in a desktop window);
- `LatticeView` -- the 2D/3D display of a lattice as a notebook cell output;
- `Session` -- the editor without its window: lattice, dislocations, history
  and background jobs, as plain Python;
- `start()` / `serve()` -- the HTTP server over a `Session`.

Importing this package starts nothing.
"""
from wurtzite.view.embed import LatticeView
from wurtzite.view.session import Session, SessionError
from wurtzite.view.server import serve, start

__all__ = ["LatticeView", "Session", "SessionError", "serve", "start"]
