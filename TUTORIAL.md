# TUTORIAL

QUICKSTART를 끝내서 `racing-sim demo`가 도는 상태에서 시작한다. 명령은 작업 폴더(`~/racing_ws`)에서, conda 환경
`racing-sim`을 켠 채로 친다.

두 부분으로 나눴다. **1부**는 시뮬레이터(홀, 트랙, 차, 센서)를 띄우고 센서 토픽이 ROS 2로 나오는 것까지다. 여기까지는 어떤
스택과도 상관없다. **2부**는 그 토픽에 주행 스택을 붙이는 것이다. 팀 스택 `racestack`을 예로 들지만, 다른 스택을 붙일 때 맞출 것은
한 쪽짜리 [docs/STACK_CONTRACT.md](docs/STACK_CONTRACT.md)에 모았다.

- 1부. 시뮬레이터 세팅과 ROS 연동
  - [1-1 띄우기](#1-1-띄우기-홀--트랙--차--센서) · [1-2 ROS 2 셸](#1-2-ros-2-셸-준비) · [1-3 토픽 확인](#1-3-토픽-확인-list--hz--echo--tf)
    · [1-4 RViz와 차 움직이기](#1-4-rviz로-보기-명령으로-차-움직이기) · [1-5 트랙](#1-5-트랙-내-덕트-트랙-배치-만들기)
    · [1-6 센서·차 설정](#1-6-센서와-차-설정-바꾸기) · [1-7 bag](#1-7-bag-녹화)
- 2부. 스택 연결
  - [2-1 계약](#2-1-붙이기-전에-계약) · [2-2 racestack 준비](#2-2-racestack-준비) · [2-3 연결 확인](#2-3-연결만-확인-1분)
    · [2-4 전체](#2-4-실차와-같은-순서로-전체-지도--레이스라인--레이스-약-8분) · [2-5 다른 스택](#2-5-다른-스택을-붙일-때)
- [부록. sim2real](#부록-실차-데이터로-맞추기-sim2real)

좌표: 덕트 트랙에서 모든 위치는 홀 바닥 좌표계 F(미터, z = 0이 바닥)다. `map` frame이 F다.

# 1부. 시뮬레이터 세팅과 ROS 연동

### 1-1. 띄우기: 홀 + 트랙 + 차 + 센서

```bash
racing-sim demo --seconds 600 --speed 0 --record ""
```

`racing-sim demo`는 `scripts/ros2_sim.py`를 다음 설정으로 부른다(실행할 때 첫 줄에 전체 명령이 나온다).

| 무엇 | 옵션 | 뜻 |
|---|---|---|
| 홀 | `--world hall_v2` (트랙 배치가 정함) | 실험 홀 디지털 트윈 v2, 커튼 닫힘 (에셋 폴더의 USD) |
| 트랙 | `--track hall_oval_v1` | 정적 덕트(Ø0.4 m) 타원, 중심선 39.9 m, 차선 1.8 m |
| 차 | `--dynamics physx --suspension real --o3 F --command-map car` | PhysX 관절 차 + 실차로 맞춘 타이어·구동계·조향 서보, 실차의 명령 변환 |
| 센서 | `--sensors scan,mid360,imu --scan-like-real v3 --imu-noise cv7 --imu-frame car` | 2D 라이다(실차 모델), Mid-360, IMU(실차 잡음, 실차 축) |
| ROS | `--domain 97` | `ROS_DOMAIN_ID` 97, CycloneDDS |

`--speed 0`은 내장 운전자를 끈다. 차는 서서 `/vesc/ackermann_cmd`를 기다리고, 센서 토픽은 계속 나온다. 600초 동안 돈다.

보여야 하는 것: `[ros2_sim] ready: map=hall_oval_v1_ducts.yaml start=(14.45,1.91,1.32) ... ROS=bundled rmw=rmw_cyclonedds_cpp domain=97 ...`
다음 5초마다 `[ros2_sim] t=... rtf=... pose=(14.45, 1.91, 1.32) v= 0.00 cmd=(0.00,0.00,stale) cmds=0 pub={...}`.

### 1-2. ROS 2 셸 준비

호스트에 ROS 2가 없어도 된다. 다른 터미널에서 ROS 2 Jazzy가 든 Docker 이미지(스택 이미지 `unicorn-rust:jazzy`, 또는
`osrf/ros:jazzy-desktop`)로 셸을 연다. 호스트에 ROS 2 Jazzy가 있으면 아래 두 변수만 맞추고 그대로 써도 된다.

```bash
docker run --rm -it --network host --ipc host --user $(id -u):$(id -g) -e HOME=/tmp \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID=97 unicorn-rust:jazzy bash
source /opt/ros/jazzy/setup.bash
```

### 1-3. 토픽 확인: list / hz / echo / tf

```bash
ros2 topic list -t
```

보여야 하는 것 (2026-11-24 실행):

```
/camera/camera_info [sensor_msgs/msg/CameraInfo]        # 카메라를 켰을 때만 메시지가 온다
/camera/depth/image_raw [sensor_msgs/msg/Image]
/camera/image_raw [sensor_msgs/msg/Image]
/car_state/odom [nav_msgs/msg/Odometry]                 # 참값
/imu/data [sensor_msgs/msg/Imu]
/initialpose [geometry_msgs/msg/PoseWithCovarianceStamped]
/livox/imu [sensor_msgs/msg/Imu]
/livox/lidar [sensor_msgs/msg/PointCloud2]
/map [nav_msgs/msg/OccupancyGrid]
/pitwall/events [std_msgs/msg/String]
/scan [sensor_msgs/msg/LaserScan]
/tf [tf2_msgs/msg/TFMessage]
/tf_static [tf2_msgs/msg/TFMessage]
/vesc/ackermann_cmd [ackermann_msgs/msg/AckermannDriveStamped]   # 시뮬레이터가 받는 명령
/vesc/odom [nav_msgs/msg/Odometry]                      # 바퀴 오도메트리
```

```bash
ros2 topic hz /scan          # 그리고 /livox/lidar, /imu/data, /car_state/odom
```

정해진 주기는 시뮬레이션 초당 `/scan` 40 Hz, `/livox/lidar` 10 Hz, `/imu/data`·`/livox/imu` 200 Hz, `/car_state/odom`·`/vesc/odom`·`/tf`
100 Hz다. 벽시계로 재면 실시간 비율(`rtf`)만큼 줄고, `ros2 topic hz`(Python) 자신도 빠른 토픽을 다 세지 못한다. 2026-11-24에 CPU
부하가 13~15일 때 잰 값: `/scan` 37.1 Hz, `/livox/lidar` 9.99 Hz, `/livox/imu` 173 Hz, `/imu/data` 77 Hz, `/car_state/odom` 66 Hz.
`/livox/lidar`가 10 Hz 가까이, `/scan`이 40 Hz 가까이 나오면 정상이다.

```bash
ros2 topic echo --once /scan --no-arr
```

```
header:
  stamp: {sec: ..., nanosec: ...}
  frame_id: laser
angle_min: -2.356194496154785
angle_max: 2.356194496154785
angle_increment: 0.004363323096185923
time_increment: 1.736111516947858e-05
scan_time: 0.02500000037252903
range_min: 0.009999999776482582
range_max: 60.0
ranges: '<sequence type: float, length: 1081>'
```

```bash
ros2 run tf2_ros tf2_echo map laser
```

보여야 하는 것: `Translation: [x, y, 0.127]` (차가 서 있으면 출발점 근처). TF 나무는
`map → base_link → laser / livox_frame / imu / camera → camera_optical`이고, `base_link`는 뒤 차축 가운데다. 센서 장착 위치는
[docs/STACK_CONTRACT.md](docs/STACK_CONTRACT.md) 1절.

### 1-4. RViz로 보기, 명령으로 차 움직이기

RViz 설정이 `config/rviz/racing_sim.rviz`에 있다(고정 frame `map`, 덕트 지도, 2D 스캔 빨강, Mid-360 높이 색, 참값 화살표, TF).
RViz가 있는 ROS 2 Jazzy(호스트, 또는 `osrf/ros:jazzy-desktop` 이미지에 `-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix`)에서:

```bash
rviz2 -d sim/config/rviz/racing_sim.rviz
```

보여야 하는 것: 검은 덕트 두 줄(지도), 덕트 안쪽 면에 빨간 2D 스캔, 홀 벽·천장까지 퍼진 Mid-360 점, `Global Status: Ok`.
(아래 그림은 Xvfb 위의 rviz2로 찍은 것이다. 차가 오른쪽 덕트 옆에 서 있다.)

![RViz](docs/img/rviz_demo.png)

명령을 보내 차를 움직여 본다(1-2의 셸에서). 0.25초보다 자주 보내야 하므로 `-r 20`:

```bash
ros2 topic pub -r 20 /vesc/ackermann_cmd ackermann_msgs/msg/AckermannDriveStamped "{drive: {speed: 0.5, steering_angle: 0.0}}"
```

보여야 하는 것: 시뮬레이터 상태 줄이 `cmd=(0.50,0.00,fresh) cmds=...`로 바뀌고 `v`가 0.5 근처. 몇 초 뒤 Ctrl-C로 멈추면
0.25초 뒤 `cmd=(0.00,...,stale)`, 차가 선다. 오래 두면 덕트에 닿는다(`/pitwall/events`에 `ego: WALL collision`).
RViz의 "2D Pose Estimate"(`/initialpose`)로 차를 아무 데나 옮길 수 있다.

### 1-5. 트랙: 내 덕트 트랙 배치 만들기

트랙 배치는 파일 두 개다.

- `<이름>.track.json`: 덕트의 중심축(덕트가 바닥에 누운 관의 축)을 점 목록으로. 연구실 `duct_sim`의 트랙 플래너
  (`track_planner.html`)가 내보내는 형식과 같고, 우리는 `closed`(닫힌 고리)와 `centerline`(차선 중심선)을 더했다.
- `<이름>.yaml`: 그 트랙을 홀 어디에 놓는지(이동, 회전)와 차의 출발점.

#### 둥근 직사각형을 도구로 만들기 (가장 쉬움)

```bash
python sim/scripts/duct/make_oval_layout.py --name my_oval --size 7,11 --radii 1.5,2.5,2.0,1.5 --lane 1.6 \
    --out-dir my_tracks --check-fig my_tracks/my_oval_check.png
```

- `--size 가로,세로`: 중심선의 크기[m] (방의 긴 축 a, 짧은 축 b 방향), `--radii`: 네 모서리 반지름(NE, NW, SW, SE),
  `--lane`: 두 덕트 표면 사이의 빈 폭[m], `--center-ab 9,5.5`: 방 좌표로 본 트랙 중심(기본값이 홀 v2의 빈 가운데).
- 홀의 벽·물체와 1 m(`--min-clear`)보다 가까우면 거절한다.

보여야 하는 것: 배치 설명(JSON)과 `clearance ... outer ... inner`, `my_tracks/`에 `my_oval.track.json`, `my_oval.yaml`.

#### 검사하고 그 트랙으로 달리기

```bash
racing-sim layout my_tracks/my_oval.yaml
```

검사 항목: 중심선이 있는지, 중심선에서 덕트 표면까지 0.35 m 이상인지, 출발점이 덕트에서 0.3 m 이상인지, 덕트가 홀의
벽·물체(높이 0.02~0.6 m)에서 1 m 이상인지. 통과하면 `racing-sim-runs/layout-<시각>/layout.png`를 그리고, 그 트랙으로
데모를 돌린다(그림만 보려면 `--no-demo`). 문제가 있으면 무엇이 문제인지 적고 멈춘다.

#### 손으로 쓰기 / 플래너로 그리기

```json
{"units": "m", "duct": {"diameter": 0.4, "hoop_spacing": 0.05},
 "runs": [{"name": "outer", "closed": true, "points": [[x, y], ...]},
          {"name": "inner", "closed": true, "points": [[x, y], ...]}],
 "centerline": [[x, y], ...]}
```

```yaml
name: my_track
hall: hall_v2
track: my_track.track.json            # yaml 기준 상대 경로
transform: {x: 10.0971, y: 3.0494, yaw_deg: -14.625}   # 트랙 좌표 -> 홀 좌표 F (이 값이면 hall_oval_v1과 같은 자리)
start: {s: 0.0, d: 0.0}               # 중심선의 호 길이 s[m], 옆 d[m]에서 중심선 방향으로 출발. 또는 {x, y, yaw_deg}
```

- 점은 0.3 m 안팎 간격이면 된다(코드가 5 cm로 다시 나눈다). 덕트 지름은 0.4 m.
- 내장 운전자(데모)는 `centerline`을 따라가므로 데모를 하려면 꼭 넣는다. 스택만 쓸 거면 없어도 된다.
- 직접 만든 배치도 `--track <yaml 경로>`로 시뮬레이터 어디서나 쓸 수 있다.

### 1-6. 센서와 차 설정 바꾸기

`racing-sim demo -- <옵션>`처럼 `--` 뒤에 시뮬레이터 옵션을 쓴다. 같은 옵션을 두 번 주면 뒤의 것이 이긴다.
전체 목록은 `python sim/scripts/ros2_sim.py --help`.

| 하고 싶은 것 | 옵션 |
|---|---|
| 카메라 켜기 | `racing-sim demo --camera` (느려진다, KNOWN_ISSUES) 또는 `-- --sensors scan,mid360,imu,camera --camera-size 640x480 --camera-hz 25` |
| 센서 빼기 | `-- --sensors scan,imu` (Mid-360을 빼면 빨라진다) |
| 라이다 잡음·최대 거리 | `-- --scan-noise 0.01 --scan-max-range 20 --scan-dropout 0.01` |
| Mid-360 점 수 | `-- --mid360-points 12000` |
| IMU 잡음 끄기 | `-- --imu-noise none` |
| 차를 O3 F 대신 PhysX 마찰만 | `-- --o3 ""` |
| 미끄러운 바닥 | `-- --tire slick` 또는 `--tire taped` (실차 맞춤의 타이어 세트) |
| 시작 위치 | `-- --start x,y,yaw` (홀 좌표 F) |
| 창 보기 | `-- --viz kit` |

내장 운전자: `--speed`(m/s), 앞을 보는 거리 `-- --autodrive-lookahead 1.2`. 내장 운전자는 굽이에서 횡가속도 2 m/s²에 맞춰 속도를 줄이고, 중심선에서 벗어나면 되돌린다. 덕트에 닿지 않는 것을 확인한 것은
`hall_oval_v1`(2.0 m/s, 60초)과 1-5의 `my_oval`(2.0 m/s, 40초)이다.

2D 라이다는 데모에서 실차 모델(`--scan-like-real v3`: 바닥 반사, 3 mm 잡음, 0.5 % 손실, 빔마다 시각)이다. 이상적인 라이다나 다른
조합은 `racing-sim` 없이 `python sim/scripts/ros2_sim.py --track hall_oval_v1 --sensors scan,imu --autodrive 2 --seconds 60`처럼
시뮬레이터를 직접 부른다(`OMNI_KIT_ACCEPT_EULA=YES`는 환경에 들어 있다).

차의 맞춘 값은 `unicorn_sim/params/vehicle_params_v2.yaml`(타이어, 구동계, 조향 서보)에 있다. 타이어·구동계 값을 바꿔 보려면
파일을 복사해 고치고 `-- --tire-options params_file=<내 파일>`을 준다(조향 서보는 `--steer-options delay=..,lag=..`).

### 1-7. bag 녹화

#### 1) 데모에서 바로 (ROS 설치 필요 없음)

```bash
racing-sim demo --seconds 30 --record gif,bag
```

결과 폴더의 `bag/`: ROS 2 bag(sqlite3, Jazzy 메시지)에 `/scan`, `/car_state/odom`, `/imu/data`, `/tf`(map → base_link).
Mid-360 점구름은 넣지 않는다(크기 때문). 30초에 약 11 MB.
읽기: `ros2 bag info runs/.../bag`(ROS가 있는 곳), 또는 Python `rosbags`(이 환경에 있음).

#### 2) 모든 토픽을 실시간으로 (Docker의 ROS 2로)

시뮬레이터를 띄운 채, 다른 터미널에서:

```bash
docker run --rm --network host --ipc host --user $(id -u):$(id -g) -e HOME=/tmp \
  -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp -e ROS_DOMAIN_ID=97 -v $PWD:/out unicorn-rust:jazzy bash -c \
  "source /opt/ros/jazzy/setup.bash; ros2 bag record -s mcap -o /out/mybag /scan /livox/lidar /imu/data /livox/imu /car_state/odom /vesc/odom /tf /tf_static"
```

Ctrl-C로 멈춘다. `mybag/`에 mcap이 남는다.

# 2부. 스택 연결

### 2-1. 붙이기 전에: 계약

1부의 토픽에 무엇이든 붙일 수 있다. 맞출 것(토픽, 형식, 주기, frame, 명령 시한 0.25 s, `--no-map-tf`, 스택 자체 시뮬레이터 끄기,
같은 지도, 시각, 점검표)은 [docs/STACK_CONTRACT.md](docs/STACK_CONTRACT.md) 한 쪽에 있다. 아래는 팀 스택 racestack으로 해 본 예다.

### 2-2. racestack 준비

racestack은 자기 README대로 받고 빌드한다. 지켜야 할 폴더 배치가 하나 있다: **racestack은 `unicorn-rs`라는 폴더에 두고, 연구실의
원래 스택 [`HMCL-UNIST/unicorn-racing-stack`](https://github.com/HMCL-UNIST/unicorn-racing-stack)(공개; 지도, `stack_master` 설정,
메시지 패키지)을 바로 옆 폴더 `unicorn-racing-stack`에 둔다.** racestack의 `docker/run.sh`가 두 폴더의 부모 폴더를 컨테이너의
`/work`에 붙이고 `/work/unicorn-rs`, `/work/unicorn-racing-stack`을 쓰기 때문이다. 둘 다 **진짜 폴더**여야 한다(심볼릭 링크로
이름만 맞추면 부모 폴더가 달라져 빌드가 실패한다). `docs/repos-stack.yaml`이 이 배치로 받는다.

```
~/racing_ws/
├── docs/  sim/                ← QUICKSTART
├── unicorn-rs/                ← racestack v0.1.0-beta (submodule crates/unicorn-slam = lidar2d-slam, pitwall)
└── unicorn-racing-stack/      ← HMCL-UNIST/unicorn-racing-stack (jazzy, repos-stack.yaml에 고정한 커밋)
```

필요한 것: Docker(sudo 없이 `docker ps`), 호스트의 Rust stable(`cargo`; racestack README의 "빌드"), 디스크 약 7 GB(이미지 3 GB, 빌드한 두 폴더 3.2 GB).

```bash
cd ~/racing_ws
python3 docs/tools/get_repos.py docs/repos-stack.yaml --base $UR     # unicorn-rs/ + unicorn-racing-stack/
cd unicorn-rs
docker build -t unicorn-rust:jazzy docker/                           # 스택 이미지 (racestack README)
cargo build --release                                                # 알고리즘 크레이트, 레이스라인 플래너 target/release/unicorn-globalplan
docker/run.sh ros/install.sh                                         # 메시지 패키지 + ROS 2 노드 -> ros/.install
docker/run.sh env CARGO_TARGET_DIR=/work/unicorn-rs/target/slam-ros bash ros/slam_install.sh   # slam_node -> target/slam-ros/prefix
cd ~/racing_ws
```

보여야 하는 것: get_repos가 `unicorn-rs: fc0db53`(태그 v0.1.0-beta), `unicorn-racing-stack: 8ce1ea5`를 찍는다(`unicorn-racing-stack`은 조직 밖
저장소라 `--base`와 상관없이 GitHub에서 받는다). `ros/install.sh` 끝에 `installed 53 nodes into /work/unicorn-rs/ros/.install`,
`slam_install.sh` 끝에 `installed into /work/unicorn-rs/target/slam-ros/prefix`.
2026-11-24 시험(새 폴더, 32코어 장비에서 `-j 10`): 이미지 1.5분(`ros:jazzy-ros-base`는 이미 받아 둔 상태), `cargo build --release` 5.8분,
`ros/install.sh` 1.5분, `slam_install.sh` 0.4분, 합쳐 약 9분. 빌드 폴더는 약 3.2 GB.
`slam_install.sh` 줄은 racestack README "빌드"의 마지막 줄과 같다. 지도 만들기와 레이스(2-4)에 필요하고,
연결 확인(2-3)에는 필요 없다.

```bash
export RACESTACK=~/racing_ws/unicorn-rs      # 안 주면 sim 옆의 unicorn-rs를 쓴다; ~/.config/racing-sim/config.yaml의 "racestack: <경로>"도 된다
racing-sim check                            # [OK] Docker, [OK] stack image, [OK] RACESTACK
```

`racing-sim stack`은 `RACESTACK`을 realpath로 풀어 쓰고, 폴더 이름이 `unicorn-rs`가 아니거나 옆에 `unicorn-racing-stack`이 없거나
빌드 결과(`ros/.install`, `ros/.msgs/install`, `target/slam-ros/prefix`, `target/release/unicorn-globalplan`)가 없으면 알려 준다.
스택 이미지 이름을 바꿨으면 `STACK_IMAGE=<이미지>`(또는 config의 `stack_image:`).
옛 배치(`~/racing_ws/racestack`, 0.1.1-beta 이전 문서)로 받았으면 `mv ~/racing_ws/racestack ~/racing_ws/unicorn-rs` 하고
get_repos를 다시 돌려 `unicorn-racing-stack`을 받은 뒤 위 빌드를 다시 한다(옛 이름에서는 `docker/run.sh`가 처음부터 실패한다).

`racing-sim stack`이 계약을 어떻게 맞추는지: 시뮬레이터에 `--scan-topic /scan_raw --initialpose-topic /sim/initialpose`
(racestack의 `scan_overlay`가 `/scan`을 냄), 레이스 때는 `--no-map-tf --odom-topic /sim/truth/odom --map <SLAM 지도>`(스택의 SLAM이
`map → base_link`와 `/car_state/odom`을 냄). 스택은 `sim_backend:=isaac`으로 자체 `gym_bridge`를 끄고 띄운다. 모두
`scripts/fullstack/run_fullstack.sh`에 있다.

### 2-3. 연결만 확인 (1분)

```bash
racing-sim stack check runs/stack_check 25
```

시뮬레이터 + 스택 컨테이너 안의 대본 운전자(중심선 순수추종)가 25초 달리고, 시작할 때의 스캔·Mid-360 한 장을 저장한다.
보여야 하는 것: `[run] simulator pid ...`, `[ros2_sim] ready`, 끝에 `[run] results in .../runs/stack_check`.

### 2-4. 실차와 같은 순서로 전체: 지도 → 레이스라인 → 레이스 (약 8분)

```bash
racing-sim stack all runs/stack_all
```

실차에서 하는 순서 그대로다: (1) 사람이 운전하는 대신 대본 운전자가 2바퀴 돌며 스택의 SLAM(`slam_node`)이 지도를 만든다,
(2) 지도를 다듬고 스택의 플래너(`unicorn-globalplan`)로 레이스라인을 만든다, (3) 오버레이(지도, 속도 × 0.4, 차의 제어기 값)를
만든다, (4) 스택이 자기 위치 추정으로 130초 레이스한다, (5) 랩 표와 그림을 만든다.
보여야 하는 것: `[stack] 1/5` ~ `5/5` 줄, `runs/stack_all/laps.md`(랩 20~21초), `fig_topview.png`, `gif_lap.gif`.
2026-11-24 베타 시험(2026-11-16 빌드, 날 SLAM 지도로 위치 추정): 4랩 21.0~21.3 s, 연속 무접촉 2랩. 타원이 대칭이라 위치 추정이
닮은 자리로 뛰면 같은 굽이 출구에서 덕트에 닿을 수 있다(KNOWN_ISSUES). 2-2대로 새로 빌드한 `slam_node`는 지도 만들기에서 `.pbstream`을
쓰고 레이스가 그것으로 위치를 추정한다. 그 경우 세 런 모두 6랩 20.25~20.75 s, 접촉 0이었다(2026-11-24). `[stack] 4/5 race (...,
map hall_oval_slam.pbstream)` 줄로 어느 쪽인지 알 수 있다(날 지도면 `hall_oval_slam_raw.yaml`).
단계별 명령과 쓴 우회책은 `docs/fullstack_sim.md`.

### 2-5. 다른 스택을 붙일 때

1-1처럼 시뮬레이터만 띄우고(필요하면 `--no-map-tf`, `--scan-topic`, `--drive-topic` 등을 `--` 뒤에), 스택을 같은 도메인에서
띄운다. 예:

```bash
racing-sim demo --seconds 600 --speed 0 --record "" -- --no-map-tf --odom-topic /sim/truth/odom   # 위치는 스택이 낸다
```

[docs/STACK_CONTRACT.md](docs/STACK_CONTRACT.md)의 점검표 9개를 차례로 확인한다. 붙었는지는 `ros2 topic hz /vesc/ackermann_cmd`가
스택의 제어 주기로 나오고 시뮬레이터 상태 줄이 `cmd=(...,fresh)`인지로 본다.

## 부록. 실차 데이터로 맞추기 (sim2real)

차량 모델을 실차 기록으로 다시 맞추거나(sysid), 시뮬레이터를 실차와 같은 자로 채점(검증 하니스)하거나, 실차 bag을
정리하는 도구는 비공개 저장소 `sim2real`에 있다(`python3 docs/tools/get_repos.py docs/repos-research.yaml --base $UR`).
데이터는 들어 있지 않다(연구실 서버에만 있음). 시작점: `sim2real/sysid/README.md`, `sim2real/docs/validation.md`.
맞춘 결과(`sysid/out/vehicle_params*.yaml`)를 `sim/unicorn_sim/params/`에 복사하면 시뮬레이터가 그 값을 쓴다.
