"""Old name of the ``ur_isaac`` package (UR-Isaac 0.1.x was ``unicorn_sim``). Kept for one release (0.2.x) so code that
still imports ``unicorn_sim`` runs; it will be removed in the next release. Use ``import ur_isaac``.

``unicorn_sim.X.Y`` is the same module object as ``ur_isaac.X.Y`` (not a copy), so classes, ``isinstance`` checks and
module state are shared: ``unicorn_sim.sim.racing_sim.RacingSim is ur_isaac.sim.racing_sim.RacingSim``.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

_OLD, _NEW = "unicorn_sim", "ur_isaac"


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, new_name: str):
        self.new_name = new_name

    def create_module(self, spec):
        self.module = importlib.import_module(self.new_name)    # the real module, registered under the old name too
        self.real_spec = self.module.__spec__
        return self.module

    def exec_module(self, module):
        # already executed by the import above; the import system has just set __spec__ to the alias spec: put the
        # real one back (reload, pickling and tracebacks see ur_isaac)
        module.__spec__ = self.real_spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_OLD + "."):
            return None
        new_name = _NEW + fullname[len(_OLD):]
        if importlib.util.find_spec(new_name) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(new_name),
                                               is_package=hasattr(importlib.import_module(new_name), "__path__"))


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

warnings.warn("the package 'unicorn_sim' is now 'ur_isaac' (UR-Isaac); 'unicorn_sim' is kept for one release",
              DeprecationWarning, stacklevel=2)

_real = importlib.import_module(_NEW)
__version__ = _real.__version__
# ``unicorn_sim.paths`` etc. as attributes once they are imported through either name
__path__: list = []          # a package, so ``import unicorn_sim.x`` goes to the finder above


def __getattr__(name):
    try:
        return importlib.import_module(f"{_OLD}.{name}")
    except ModuleNotFoundError:
        raise AttributeError(name) from None
