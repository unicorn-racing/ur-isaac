# Static duct track (`unicorn_sim/worlds/duct/`, 2026-11-24)

Fabric flex ducts (Ø0.4 m, lying on the floor) as track boundaries in a hall world. This is the static variant: the ducts do
not move when hit. The geometry ideas and the planner file format come from the lab's `duct_sim`
(the lab's duct_sim repository flexible_duct_isaac, commit 3936853): `layout.resample` is copied from its `layout.py`,
and the weave textures (`textures/weave_*.png`) and colours (yellow fabric, black hoops) come from its `builder.py`/`geometry.py`.

| file | what |
|---|---|
| `layout.py` | `track.json` (duct_sim planner format: `runs` = duct axes; ours adds `closed` and `centerline`) + placement yaml (`layouts/<name>.yaml`: hall, track file, transform into the hall floor frame F, start pose) |
| `geometry.py` | numpy only: tube mesh with a slight bulge between hoops (5 cm stations), hoop bands every 0.1 m, capsule chain (0.3 m segments, r 0.2 m, axis at z 0.2 m), footprint raster -> map_server map |
| `spawn.py` | USD: `/World/Duct/visual/*` (meshes the 2D lidar and Mid-360 ray-cast), `/World/Duct/collision/*` (static capsules, friction 0.8/0.7) |
| `ros2_track.py` | `scripts/ros2_sim.py --track <layout>` (+ `--no-map-publish`, `--track-map-dir`) |
| `layouts/hall_oval_v1.*` | 9 x 13 m rounded rectangle (centre line 39.9 m, corner radii 2.0/3.0/2.5/2.0 m), lane 1.8 m between the duct surfaces, in hall v2's open middle (outer duct ≥ 1.43 m from any hall object/wall, 0.02-0.6 m slice) |
| `layouts/hall_asym_v1.*` | asymmetric rounded polygon in the same place (centre line 40.1 m): corner radii 1.8-3.4 m, a chicane (1.4 m inward, four 28° bends) on the start side, unequal and angled sides, lane 1.8 m except 1.6 m on the long left side; outer duct ≥ 1.42 m from the hall. Map self-match against itself rotated 180° 0.28 (oval 0.76), mirrored 0.46 (oval 0.89) (sim2real `scripts/asym/symmetry_score.py`) |

Make a layout: `python scripts/duct/make_oval_layout.py --name <name> --center-ab 9,5.5 --size 9,13 --radii 2,3,2.5,2 --lane 1.8 --check-fig fig.png`
Any corners: `python scripts/duct/make_poly_layout.py --name <name> --vertices "x,y,r; x,y,r; ..." --lane 1.8 [--side-lanes i:w] --check-fig fig.png`
(polygon corners in the track frame, counter-clockwise, each with its fillet radius; a right-hand vertex makes a kink or chicane;
it refuses radii too small for the ducts, a pinched lane, or a layout closer than `--min-clear` to the hall). `hall_asym_v1` was made with
`--vertices "5.2,-6,2.0; 5.2,-2.4,2.6; 3.8,0.2,2.6; 3.8,1.8,2.6; 5.2,4.4,2.6; 5.2,7.2,1.8; -3.5,7.3,3.4; -4.8,-4,2.2" --side-lanes 6:1.6`.

Look: `--duct-look yellow` (default, duct_sim's yellow fabric and black hoops) or `--duct-look grey` (the hall's real grey ducts, dark
hoops; albedo from the 2026-11-23 hall video frames, scaled by the hall floor's albedo; `spawn.LOOKS`). Colours only: the lidars and
colliders see the same geometry.

A box outside the outer duct cannot serve as a landmark for the 2D lidar: the beam is at 0.19 m and the Ø0.4 m duct hides
everything behind it. Asymmetry has to come from the duct shape (corners, chicane, lane width).
(it refuses a layout closer than `--min-clear` to the hall). A planner drawing (`duct_sim/tools/track_planner.html`) can be used instead:
put its `track.json` next to a placement yaml.

`--track` in `ros2_sim.py`: sets `--world` (the layout's hall) and `--start` when not given; the sim's contact map
(`wall_contacts`, `/pitwall/events`) is the duct footprint at 5 cm, so a contact is a physical touch of a duct; `/map` carries
`--map` if given (e.g. the stack's SLAM map), else the duct map; `--no-map-publish` sends none.

Not modelled: duct deformation and sliding when hit (duct_sim's articulated/cloth variants), duct ends/joints, sag between hoops
under its own weight (the tube is a straight-sided sleeve with a 8 mm bulge).
