# Analysis

Research tools used to evaluate FastFIB results. They are not part of the
FastFIB application:

- nothing here imports `fastfib` or `fastfib_server`;
- nothing in the application, its tests or its environment uses this folder;
- the folder is left out of release archives (see `.gitattributes`).

Each folder is self-contained, with its own `requirements.txt`. Create an
environment inside the folder you want to use and run it from there:

```bash
cd analysis/<folder>
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

| Folder | Purpose |
| --- | --- |
| [edge_transition](edge_transition/README.md) | 2D edge-transition resolution analysis, a Python port of the `fibsem-fiji` estimator (BSD 3-Clause, see its `LICENSE.fibsem-fiji`) |
| [edge_transition_3d](edge_transition_3d/README.md) | 3D extension of the same estimator for isotropic volumes; [scientific method](edge_transition_3d/SCIENTIFIC_METHOD.md) |

Tests run inside each folder's own environment, for example:

```bash
cd analysis/edge_transition && .venv/bin/python -m unittest test_edge_transition.py
```
