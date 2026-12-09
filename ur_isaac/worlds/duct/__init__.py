"""Static duct track (fabric flex ducts, Ø0.4 m, lying on the floor) as a separate world module.

``layout.py``: track.json (duct_sim planner format) + placement yaml (``layouts/``); ``geometry.py``: numpy tube mesh,
capsule chain, occupancy map; ``spawn.py``: USD authoring (needs a running Kit). See ``README.md``.
"""
from .layout import DuctLayout, load_layout  # noqa: F401
