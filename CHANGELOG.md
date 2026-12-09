# 바뀐 것

## 0.2.0 (2026-12-09): 이름이 UR-Isaac으로

시뮬레이터 이름이 UR-Isaac이 됐다(저장소 `unicorn-racing/ur-isaac`, 옛 `sim`, `sim-isaac`). 동작은 그대로다.

| 무엇 | 옛 이름 (0.1.x) | 새 이름 | 옛 이름은 |
|---|---|---|---|
| Python 패키지 | `unicorn_sim` | `ur_isaac` | `import unicorn_sim...`이 경고를 내고 **같은 모듈 객체**를 준다(클래스·isinstance·전역 상태 공유) |
| pip 배포 이름 | `unicorn-sim` | `ur-isaac` | 받은 뒤 한 번 `pip uninstall -y unicorn-sim && pip install -e .` |
| 명령 | `racing-sim` | `ur-isaac` | `racing-sim`이 한 줄 안내를 찍고 같은 명령을 돈다 |
| conda 환경 (install.sh 기본) | `racing-sim` | `ur-isaac` | 있는 환경의 이름은 바꾸지 않는다(그대로 써도 된다). `UR_ISAAC_ENV`, 없으면 `RACING_SIM_ENV`를 읽는다 |
| 에셋 위치 환경 변수 | `RACING_SIM_ASSETS` | `UR_ISAAC_ASSETS` | 새 것이 없으면 옛 것을 읽는다 |
| 설정 파일 | `~/.config/racing-sim/config.yaml` | `~/.config/ur-isaac/config.yaml` | 새 것이 없으면 옛 것을 읽고 옮기는 명령을 알려 준다(자동으로 옮기지 않음) |
| 에셋 폴더 | `~/.local/share/racing-sim/assets` | `~/.local/share/ur-isaac/assets` | 같음. `fetch-assets`는 새 위치에 쓴다 |
| 결과 폴더 기본 | `./racing-sim-runs/` | `./ur-isaac-runs/` | |

옛 이름들은 이번 릴리스(0.2.x) 동안만 남기고 다음 릴리스에서 뺀다. 클래스·모듈 이름 `RacingSim`, `RacingSimCfg`, `sim/racing_sim.py`는
그대로다. 아래의 옛 항목은 그때의 이름(`unicorn_sim`, `racing-sim`)으로 적혀 있다.

## 다음 버전 (작업 중, 2026-11-26 room-i104)

- `unicorn_sim/worlds/race_props.py`(2026-11-30): 밖에서 움직이는 다른 차 `GhostCar`(상자·원기둥으로 만든 차 모양 + detection box,
  카메라에 보임, 물리 없음, 라이다에는 안 보임)와 정적 장애물 상자 `spawn_box`(충돌체 있음). 카메라 스택 시험용.
- RoboRacer식 detection box(2026-11-29): `RacingSimCfg.detection_box` / `ros2_sim.py --detection-box`. 12 × 12 × 20 cm 흰 상자가
  뒷바퀴 축 위 차체 윗면(USD z 0.030)에 선다(보이기만 함: 질량·충돌 없음, 라이다는 아직 못 봄).
- 카메라 위치 `RacingSimCfg.camera_mount`, `camera_pitch_deg` / `--camera-mount box|x,y,z,pitch`. `box`는 상자 앞면
  (0.065, 0, 0.24) m, 10° 아래(`UNICORN_5.BOX_CAMERA_MOUNT`): 높이 0.12–0.24 × 아래 0–30°의 RTX 후보에서 앞바퀴 둘이 다
  보이고 지평선이 44 %에 오는 것으로 고름(`scripts/camera_mount_search.py`). ROS TF `camera`, `camera_optical`도 따라감.
- 고침(2026-11-29): O3(타이어 모델)에서 `/vesc/odom` 속도(`RacingSim.wheel_speed()`)가 뒷바퀴 관절 속도였는데, O3의 바퀴 관절은
  포화된 속도 구동(0.4 N·m, 이득 1000)으로 구동계를 따라갈 뿐이라 매 걸음 약 ±0.3 m/s로 떨었다. 10 ms 안에 최대 1.25 m/s씩 뛰었고
  (참 속도 0.085), 100 Hz로 읽으면 0.1–0.5 s 평평하다가 ±0.6 m/s 계단이 되어 급제동 때 스택 위치 추정을 0.6–0.9 m 앞으로 끌었다.
  이제 기본(`RacingSimCfg.wheel_speed_source="auto"`, `ros2_sim.py --wheel-speed`)은 구동계의 모터 속도(`TireForces.vw`, 실차 VESC가
  ERPM으로 내는 것)다. `joint`는 예전 값을 그대로 낸다. 점검 `scripts/check_wheel_speed.py`(가속 → 급제동, 물리만).
- 새 월드 `--world room_i104`: 연구실 I104호(12.6 × 29.1 m L자 방, 천장 4.54 m). 벽·바닥·기둥은 2026-11-26 MID-360 지도에서,
  책상 줄·캐비닛·선반·상자·덕트 묶음과 바닥의 알루미늄 덕트는 물체마다 따로 만든 USD(sim-assets `room_i104/`, `tools/room_i104/`).
  걸어 다닌 북쪽에서 시뮬 2D 스캔 대 실제 지도 거리 중앙값 0.8–1.0 cm(덕트가 있던 판으로 잼).
- `scripts/check_world.py`: 월드 USD에서 ROS 없이 차를 몰고, 2D 스캔을 월드 좌표로 바꿔 실제 지도 점(레이저 높이 ±5 cm)과의
  거리를 잰다(지도에 그 높이 점이 없는 곳은 따로 셈).
- `scripts/render_world.py`: 월드 USD의 RTX 그림(고정 시점 + 차 앞 카메라). 시점 카메라는 리셋 전에 만든 Isaac Lab Camera.
- 월드(`--world`)의 바닥이 RTX에서 어둡고 얼룩졌던 것: RacingSim의 바닥 평면이 월드의 바닥과 같은 z = 0에 있어 둘이 번갈아
  그려졌다(z 싸움). `spawn_hall`이 바닥 평면을 보이지 않게 한다(충돌은 그대로 차의 바닥). 경동홀의 나무 바닥이 이제 보인다.
- 월드별 RTX 노출 `--world-exposure`(기본 hall_v2 +1, room_i104 +0.5 stop; `hall_world.set_exposure`). 조명을 2.5배 해도
  평균 밝기가 0.29 → 0.31이던 것이 +1 stop으로 0.45(실제 프레임 0.42–0.61).
- `scripts/view_world.py`: 월드와 차를 띄워 WebRTC 라이브스트림으로 둘러보기(`PUBLIC_IP=... --livestream 1`).
- room_i104의 바닥 덕트는 빠졌다(트랙은 `--track`으로 원하는 대로). 바닥은 bag 프레임 사진 타일.
- 사람 NPC `unicorn_sim/worlds/people.py`(`Pedestrian`): sim-assets `tools/people/build_avatar.py`로 만든 UsdSkel 아바타가 경로를
  걷거나(웨이포인트마다 멈춤, 그 자리에서 돌기) 서 있다. 걷는 동작은 절차적 보행 주기(엉덩이 ±24°, 무릎 55°, 팔 흔들기), 가장 낮은 발이
  바닥에 닿게 몸을 내림. 카메라는 스키닝된 메시를, 두 라이다는 뼈에 붙인 캡슐을 본다(`RacingSim.add_occluder`: 레이 캐스터가
  움직이는 메시를 따라가려면 물리 몸체가 필요해서). 물리는 없음(차가 사람을 지나감). `scripts/check_people.py`,
  `view_world.py --people <아바타>`.
- `RacingSim.add_occluder(fn)`: 레이 캐스터가 못 보는 움직이는 것을 `scan()`(sweep 아님)과 `points()`에 넣는다. 없으면 그대로.

## 다음 버전 (작업 중, 2026-11-24 asym-track)

- slam_node를 racestack의 지금 소스로 우리 폴더에 빌드하는 `scripts/fullstack/build_slam_node.sh`(racestack 사본은 읽기만 한다)와,
  그 빌드를 쓰는 `SLAM_BUILD`, 매핑에서 IMU를 켜는 `MAP_IMU=1`(`run_fullstack.sh`). `racing-sim stack all`은 매핑이 `.pbstream`을
  썼으면 그것으로 위치를 추정한다(`LOCALIZE_ON=raw`면 전처럼 날 지도). 넣지 않으면 전과 같다(`docs/fullstack_sim.md`).
- `scripts/fullstack/render_still.py --chase`가 빈 그림을 내던 것을 고쳤다. 원인은 둘이다. 추적 카메라를 `sim.reset()` 뒤에 맨
  replicator render product로 만들었고, 관절 차는 RTX 카메라에 보이지 않는다. 이제 `replay_viz.py`와 같은 방법을 새 모듈
  `scripts/fullstack/chase_cam.py`로 함께 쓴다(reset 전에 만든 Isaac Lab Camera와, 물리 없는 차 사본). `render_still`에서는 사본을
  추적 프레임에만 보이게 해 앞 카메라 그림이 그대로다(픽셀 차이 평균 0.5~1.2, RTX 잡음). `replay_viz.py`의 출력은 비트까지 그대로다.
- O3 타이어 옵션 `diff`의 기본값을 `slip`에서 `offset`으로 바꿨다(`unicorn_sim/sim/tire_forces.py`). `slip`은 도넛처럼 한 차축의
  두 바퀴가 반대로 움직일 때 비율이 끝없이 커지는 버그였다(`docs/o3_slip.md` 1, 4절). `--o3 F`(이미 `diff=offset`)와
  `tire_model` 없는 차는 비트까지 그대로다. 하니스(w2 + h1115): grip 위치 오차 0.166 → 0.161 m(1 s), slip 0.486 → 0.420 m.
  slip 창의 방향·요레이트 오차는 커진다(바퀴마다 접촉 하중이 남아 있어서; 미끄럼은 F를 쓴다).
- 덕트 색 옵션 `--duct-look grey`(`ros2_sim.py --track`과 함께): 홀의 실제 덕트처럼 회색 천과 어두운 테. 기본은 그대로 노랑
  (`unicorn_sim/worlds/duct/spawn.py`의 `LOOKS`).
- 비대칭 덕트 트랙 `hall_asym_v1`(`unicorn_sim/worlds/duct/layouts/`)과 그것을 만든 도구 `scripts/duct/make_poly_layout.py`
  (모서리마다 반지름이 다른 다각형, 꺾임, 변마다 다른 차선 폭).

## 다음 버전 (작업 중, 2026-11-25 carbon-car)

- 새 차 `UNICORN_carbon`(`--chassis carbon`, `RacingSimCfg.chassis="carbon"`): Traxxas Slash 4x4 구동계·서스펜션 부품을 카본 플레이트에
  얹은 차. 부품 사진(무게, 자)으로 만듦(sim-assets `tools/carbon/`, `car/chassis/carbon/carbon.usda`). 11 몸체(차대, 바퀴마다 수직 서스펜션
  슬라이더, 앞 조향, 바퀴), 휠베이스 325 mm, 윤거 290 mm, 4.34 kg. 센서는 UNICORN_5와 같은 장착 위치(뒤 차축 기준). 바퀴, 배터리, 센서·컴퓨터,
  스프링은 가정이다(`tools/carbon/README.md`).
- `scripts/fullstack/replay_viz.py --chassis`: 그리는 차를 고른다(기본 dw).

## 0.1.1-beta (2026-11-24)

- 연구실 공용 바탕 저장소에 기대지 않는다. 그 저장소에서 쓰던 것을 이 저장소로 옮겼다: 차 설정 `unicorn_sim/vehicles/UNICORN_5.py`,
  `UNICORN_light.py`(치수, 구동기, 서스펜션, 센서 장착과 센서 만드는 함수), Mid-360 스캔 패턴 코드 `unicorn_sim/sensors/`,
  지도 → 벽 메시 `unicorn_sim/worlds/map_track.py`, 애커만 바퀴 나누기 `unicorn_sim/wheel_control.py`. 값과 동작은 그대로다.
- 차·센서 USD와 Mid-360 스캔 패턴은 에셋 묶음 `sim-assets-0.1.1-beta`의 `car/`로 옮겼다(`unicorn_sim/paths.py`의 `car_usd`,
  `mid360_pattern_csv`). `install.sh`는 Isaac Sim 6.2.0, Isaac Lab 3.0.0, 이 저장소만 설치한다. `racing-sim check`는 차 USD도 본다.
- `scripts/ros2/send_initialpose.py`, `probe_bridge.py`가 없는 경로에서 ROS 2 모듈을 읽던 것을 고쳤다.
- MIT 라이선스(`LICENSE`), 제3자 고지(`NOTICE.md`), 에셋 출처(`PROVENANCE.md`).
- 스택 받기(TUTORIAL 2-2): `docs/repos-stack.yaml`이 racestack을 `unicorn-rs/`에, 원래 스택 `HMCL-UNIST/unicorn-racing-stack`을
  그 옆 `unicorn-racing-stack/`에 받는다(racestack의 빌드가 그 배치를 가정한다; 전에는 `racestack/` 하나만 받아 빌드가 실패했다).
  `racing-sim stack`과 `racing-sim check`는 `RACESTACK`을 realpath로 풀고 폴더 이름, 옆 폴더, 빌드 결과를 확인한다. `RACESTACK`이
  없으면 sim 옆의 `unicorn-rs`를 쓴다. 레이스라인 플래너는 `target/release/unicorn-globalplan`(racestack README의 `cargo build
  --release`)에서도 찾는다. 스택 이미지 이름은 `STACK_IMAGE`로 바꿀 수 있다(기본 `unicorn-rust:jazzy`).

## 0.1.0-beta (2026-11-24)

연구실 공유용 첫 베타. 연구실 저장소 `HMCLab_Isaac`의 `isaaclab3` 브랜치(커밋 `7be4fd5`)에서 레이싱 시뮬레이터 부분을
떼어 냈다(새 이력; 옛 이력은 원래 저장소에 있다).

- 들어간 것: RacingSim(PhysX 관절 차, 2D 라이다·Mid-360·IMU·카메라), O3 차 변형 F(`--o3 F`), 홀 트윈 v2(`--world hall_v2`,
  커튼 닫힘), 정적 덕트 트랙과 배치 형식(`--track`, 타원 `hall_oval_v1`), `scripts/ros2_sim.py`(ROS 2 인터페이스),
  스택 전체 연결 스크립트(`scripts/fullstack/`).
- 새로 만든 것: `racing-sim` 명령(`check`, `demo`, `layout`, `stack`, `fetch-assets`), 내장 순수추종 운전과 녹화
  (`--autodrive`, `--record-dir`; GIF, ROS 2 bag), 트랙 배치 검사와 그림(`unicorn_sim/preview.py`), `install.sh`,
  에셋 위치를 환경 변수·설정 파일로 정하기(`unicorn_sim/paths.py`).
- 옮기며 바꾼 것: 모듈 경로 `hmclab_isaac.envs.racing.sim` → `unicorn_sim.sim`, `hmclab_isaac.worlds.{hall,duct}` →
  `unicorn_sim.worlds.{hall,duct}`, `hmclab_isaac.utils.{ros2,o3_presets}` → `unicorn_sim.{ros2,o3_presets}`.
  차량 값 파일은 `sysid/out/` → `unicorn_sim/params/`. 연구실 장비의 경로는 모두 뺐다(홀 USD는 에셋 폴더에서,
  스택은 `RACESTACK`에서 찾는다). 옵션의 기본값과 동작은 원래 코드와 같다.
- 빠진 것: 홀 v1(`--world hall_v1_flat`은 에셋이 있을 때만), sysid·검증·실차 데이터 도구(비공개 저장소 `sim2real`).
