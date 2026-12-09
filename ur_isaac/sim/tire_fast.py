"""O3 per-step work as one CUDA graph (``tire_options["cuda_graph"]=True``, GPU only).

Without it, every physics step of the O3 car runs :meth:`RacingSim._physx_targets` eagerly: about 950 small torch
kernels (tire maths with 4 substeps, wheel geometry, steering split, anti-roll bars), each launched from Python
(~4-5 us of host time apiece, ~5 ms per step at 64 cars against ~2 ms for the PhysX step itself). Here the same
function is captured once into a CUDA graph and replayed every step, so the arithmetic is the same kernels in the same
order (the results are those of the eager path; checked bit for bit, see ``docs/o3_fast.md``).

Per step (:meth:`GraphStep.__call__`):

1. *refresh* (eager): the articulation data the targets read (body poses and velocities, joint positions and
   velocities, root pose) and the wheel contact sensor are refreshed in place by touching their properties; PhysX tensor
   reads cannot be captured. Their buffers are pointer-stable (checked every step).
2. *replay*: the captured :meth:`RacingSim._physx_targets` writes the wheel / steering / anti-roll targets and the tire
   wrenches into fixed buffers; the drivetrain state of :class:`TireForces` is updated in place.
3. *write* (eager): the same setters as :meth:`RacingSim._write_physx_targets` (joint ids as fixed warp arrays) hand
   these buffers to the actuators and the wrench composer.

The first call runs eagerly (it is that step; it also warms up kernels and torch.compile), the second captures and
replays. A new :class:`TireForces` (``set_tire``) or a different set of data buffers triggers a re-capture.

Limits: the state tensors of :class:`TireForces` must be changed in place (``tf.vw[:] = ...``, as the harness and
``reset`` do), not rebound; the commands ``RacingSim._cmd_speed`` / ``_cmd_steer`` / ``steer_zero_offset`` likewise (all
RacingSim code does). ``fz_source="joint"`` reads the PhysX joint forces in the refresh.
"""
from __future__ import annotations

import torch

STATE = ("vw", "sp", "integ", "cur", "a_lat", "a_lt", "cmd_buf", "fz_f")
"""Drivetrain / filter state of :class:`TireForces`, updated in place by the graph."""


def _t(x):
    return x.torch if hasattr(x, "torch") else x


class GraphStep:
    """Replaces :meth:`RacingSim._apply_physx` of an O3 car on a CUDA device (see the module docstring)."""

    def __init__(self, rs):
        self.rs = rs
        self.graph: torch.cuda.CUDAGraph | None = None
        self.out = None
        self._tf = None
        self._ptrs = None
        self.n_captures = 0
        self.n_replays = 0
        self.stream = torch.cuda.Stream(device=rs.device)
        import warp as wp

        ids = lambda x: None if x is None else wp.array(list(x), dtype=wp.int32, device=str(rs.device))
        self._ids = dict(wheel=ids(rs._wheel_ids), steer=ids(rs._steer_ids), arb=ids(rs._arb_ids),
                         sus=ids(getattr(rs, "_sus_ids", None)) if rs._sus_targets is not None else None)

    # ------------------------------------------------------------------ pieces
    def _refresh(self) -> tuple:
        """Touch every data property the targets read (refreshes them in place); returns their data pointers."""
        rs = self.rs
        d = rs.robot.data
        props = [d.body_com_pos_w, d.body_com_lin_vel_w, d.body_link_quat_w, d.joint_pos, d.root_link_quat_w]
        if rs._arb_ids is not None:
            props.append(d.joint_vel)
        tires = rs.tires
        if tires.fz_source == "contact":
            props.append(tires.sensor.data.net_forces_w)
        elif tires.fz_source == "joint":
            props.append(tires.refresh_joint_force())
        return tuple(_t(p).data_ptr() for p in props)

    def _body(self):
        """:meth:`RacingSim._physx_targets` with the drivetrain state written back into its own tensors."""
        tires = self.rs.tires
        tf = tires.tf
        keep = {k: getattr(tf, k) for k in STATE if getattr(tf, k, None) is not None}
        tires.graph_reads = True
        try:
            out = self.rs._physx_targets()
        finally:
            tires.graph_reads = False
        for k, t in keep.items():
            new = getattr(tf, k)
            if new is not t:
                t.copy_(new)
                setattr(tf, k, t)
        return out

    def _capture(self) -> None:
        self.graph = None
        g = torch.cuda.CUDAGraph()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(g, stream=self.stream):
            self.out = self._body()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph = g
        self.n_captures += 1

    def _write(self, wheel, steer, tau) -> None:
        """:meth:`RacingSim._write_physx_targets` with the joint ids as fixed warp arrays (not re-made from the lists
        every step)."""
        rs = self.rs
        rs.tires.write_wrench()
        cmd = rs.robot.actuators.target_command
        cmd.set_velocity_index(value=wheel, joint_ids=self._ids["wheel"])
        cmd.set_position_index(value=steer, joint_ids=self._ids["steer"])
        if rs._sus_targets is not None:
            cmd.set_position_index(value=rs._sus_targets, joint_ids=self._ids["sus"])
        if tau is not None:
            cmd.set_effort_index(value=tau, joint_ids=self._ids["arb"])

    # ------------------------------------------------------------------ step
    def __call__(self) -> None:
        rs = self.rs
        ptrs = self._refresh()
        if self.graph is None or rs.tires.tf is not self._tf or ptrs != self._ptrs:
            if self._tf is not rs.tires.tf or ptrs != self._ptrs:
                # first step with this TireForces / these buffers: eager (this is the step), capture on the next
                self.graph = None
                self._tf, self._ptrs = rs.tires.tf, ptrs
                self._write(*self._body())
                return
            self._capture()
        self.graph.replay()
        self.n_replays += 1
        self._write(*self.out)


def make_graph_step(rs) -> GraphStep | None:
    """The CUDA-graph step of a started RacingSim, or None (no ``tire_model``, option off, or not on a CUDA device)."""
    if rs.tires is None or rs.tires.tf.opt.get("cuda_graph", False) is not True:
        return None
    if not str(rs.device).startswith("cuda"):
        return None
    return GraphStep(rs)
