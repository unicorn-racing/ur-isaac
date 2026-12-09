"""Named O3 car variants (2026-11-24).

``F`` is the variant of ``docs/o3_slip.md`` section 2: the Pacejka tire model with the additive left/right drive split, the
fitted axle loads, the fitted mass properties and the fitted steering servo in front of a stiff drive. In ``scripts/ros2_sim.py`` and ``scripts/validate/run_validate.py`` (``--o3 F``, backend physx_tires)
``--o3 F`` is exactly

    --tire-model pacejka --tire-options substeps=1,diff=offset,fz_source=model,mass_props=fitted --steer-actuator fitted

Options given on the command line next to ``--o3`` are added on top (``--tire-options k=v`` entries override the preset's
entry of the same key; ``--steer-options`` are passed through). Without ``--o3`` nothing changes.
"""
from __future__ import annotations

O3_PRESETS: dict[str, dict] = {
    "F": {
        "tire_model": "pacejka",
        "tire_options": {"substeps": 1, "diff": "offset", "fz_source": "model", "mass_props": "fitted"},
        "steer_actuator": "fitted",
    },
}


def _kv(text: str) -> dict:
    out: dict = {}
    for kv in filter(None, (text or "").split(",")):
        k, v = kv.split("=")
        out[k] = v
    return out


def _kv_text(d: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in d.items())


def apply_to_args(args, name: str) -> None:
    """Fill ``args.tire_model``, ``args.tire_options`` (text k=v,...) and ``args.steer_actuator`` from preset ``name``."""
    if not name:
        return
    if name not in O3_PRESETS:
        raise SystemExit(f"--o3: unknown preset {name!r} (known: {', '.join(O3_PRESETS)})")
    p = O3_PRESETS[name]
    if getattr(args, "tire_model", "") not in ("", p["tire_model"]):
        raise SystemExit(f"--o3 {name}: conflicts with --tire-model {args.tire_model}")
    args.tire_model = p["tire_model"]
    opts = {k: str(v) for k, v in p["tire_options"].items()}
    opts.update(_kv(getattr(args, "tire_options", "")))
    args.tire_options = _kv_text(opts)
    if getattr(args, "steer_actuator", "") not in ("", p["steer_actuator"]):
        raise SystemExit(f"--o3 {name}: conflicts with --steer-actuator {args.steer_actuator}")
    args.steer_actuator = p["steer_actuator"]


def cfg_kwargs(name: str) -> dict:
    """RacingSimCfg keyword arguments of preset ``name`` (tire_model, tire_options, steer_actuator)."""
    p = O3_PRESETS[name]
    return {"tire_model": p["tire_model"], "tire_options": dict(p["tire_options"]), "steer_actuator": p["steer_actuator"]}
