# 다른 스택을 붙일 때의 계약 (sim 0.1.1-beta)

시뮬레이터(`scripts/ros2_sim.py`, `ur-isaac demo`)는 실차의 드라이버(Hokuyo, Livox, IMU, VESC)와 스택에 딸린 2D 시뮬레이터
(`gym_bridge`)가 내던 토픽을 같은 이름·형식으로 낸다. 어떤 ROS 2 스택이든 아래를 맞추면 붙는다. 값은 코드
(`scripts/ros2_sim.py`, `ur_isaac/ros2.py`)와 2026-11-24 실행에서 확인한 것이다. 자세한 근거는 `docs/ros2_bridge.md`. 예로 붙인 스택은 racestack `v0.1.0-beta`(`docs/repos-stack.yaml`: 폴더 `unicorn-rs`, 옆에 진짜 폴더 `unicorn-racing-stack`; 받기와 빌드는 TUTORIAL 2-2, 확인한 것은 KNOWN_ISSUES).

## 1. 시뮬레이터가 내는 것

주기는 **시뮬레이션 초당** 값이다(물리 200 Hz를 나눈 값; 옵션으로 바꿈). 실시간보다 느리면 벽시계 주기도 그 비율로 준다.

| 토픽 (옵션) | 형식 | 주기 | frame | 내용 |
|---|---|---|---|---|
| `/scan` (`--scan-topic`, `--scan-hz`) | `sensor_msgs/LaserScan` | 40 Hz | `laser` | 1081빔, −135°~+135°, 0.25° 간격. 실차 모델(`--scan-like-real v3`, 데모·스택 기본): 잡음 3 mm, 바닥 반사, 빔이 안 맞으면 65.533, `range_min/max` 0.01/60, 헤더 시각 = 첫 빔(발행보다 28.18 ms 앞), `time_increment` 1.736e-5 s. 이 옵션이 없으면 안 맞은 빔은 `inf`, 시각 = 발행 스텝 |
| `/livox/lidar` (`--points-hz`) | `sensor_msgs/PointCloud2` | 10 Hz | `livox_frame` | Mid-360, 24000점(`--mid360-points`). 필드 `x y z intensity`(float32) `tag line`(uint8) `timestamp`(float64): `livox_ros_driver2`와 같은 배치 |
| `/imu/data` (`--imu-hz`) | `sensor_msgs/Imu` | 200 Hz | `imu` | 차체 IMU, 자세 없음(`orientation_covariance[0] = -1`). `--imu-frame car`(데모·스택 기본)이면 실차처럼 x가 뒤(TF도 180° 돎). `--imu-noise cv7`이면 실차 잡음 |
| `/livox/imu` | `sensor_msgs/Imu` | 200 Hz | `livox_frame` | Mid-360 내장 IMU. **가속도 단위 g** (실차 드라이버와 같음) |
| `/car_state/odom` (`--odom-topic`, `--odom-hz`) | `nav_msgs/Odometry` | 100 Hz | `map` → `base_link` | **참값** 자세와 차체 기준 속도 |
| `/vesc/odom` (`--wheel-odom-topic`) | `nav_msgs/Odometry` | 100 Hz | `odom` → `base_link` | 바퀴 오도메트리(뒷바퀴 회전 속도 + 명령 조향각으로 낸 요레이트를 적분). `odom → base_link` TF는 내지 않는다 |
| `/tf` | `tf2_msgs/TFMessage` | 100 Hz | `map → base_link` | 참값. `--no-map-tf`로 끈다 |
| `/tf_static` (transient local) | `tf2_msgs/TFMessage` | 시작 때 | `base_link →` | `laser` (0.270, 0, 0.127), `livox_frame` (0.300, 0, 0.225), `imu` (0.100, 0, 0.127), `camera`·`camera_optical` (0.316, 0, 0.051). `--no-laser-tf`로 `laser`를 뺀다 |
| `/map` (reliable, transient local) | `nav_msgs/OccupancyGrid` | 시작 때 한 번 | `map` | `--track`이면 덕트 바닥 윤곽(5 cm 칸), `--map <yaml>`을 주면 그 지도, `--no-map-publish`면 안 냄. `--map-period`로 반복 |
| `/camera/image_raw`, `/camera/camera_info` | `Image`(rgb8), `CameraInfo` | 25 Hz | `camera_optical` | `--sensors ...,camera`일 때만 메시지가 나온다(토픽 이름은 늘 보인다). 640×480 |
| `/pitwall/events` | `std_msgs/String` | 사건마다 | | 덕트·벽 접촉 시 `ego: WALL collision` (`gym_bridge`와 같음) |
| `/clock` | `rosgraph_msgs/Clock` | 스텝마다 | | `--time sim`일 때만 |

`base_link`는 **뒤 차축 가운데**(실차의 ROS 기준점)다. TF 나무: `map → base_link → {laser, livox_frame, imu, camera → (camera_optical)}`.

## 2. 시뮬레이터가 받는 것

| 토픽 (옵션) | 형식 | 내용 |
|---|---|---|
| `/vesc/ackermann_cmd` (`--drive-topic`) | `ackermann_msgs/AckermannDriveStamped` | `drive.speed` [m/s], `drive.steering_angle` [rad]. **마지막 명령이 0.25 s(벽시계)보다 오래되면 속도 0**(조향은 그대로 두고 차가 멈춘다). 스택의 제어 주기는 이보다 빨라야 한다 |
| `/initialpose` (`--initialpose-topic`) | `geometry_msgs/PoseWithCovarianceStamped` | 차를 그 자세(map)로 옮긴다. best-effort로 받으므로 RViz의 reliable 발행도 받는다 |

`--command-map car`(데모·스택 기본)이면 명령이 실차의 VESC 변환과 맞춘 구동기 지도를 거친다: 실제 속도 = 명령 × 1.087,
실제 조향 = 0.7535 × 명령 − 2.46°. 실차와 같으므로 스택은 실차용 값 그대로 쓴다. 실차의 `ackermann_to_vesc`, VESC 드라이버는
띄우지 않는다(시뮬레이터가 그 자리다).

## 3. 위치: 참값으로 달릴까, 자기 위치 추정으로 달릴까

- **참값**: `/car_state/odom`과 `map → base_link`를 그대로 쓴다. 제어·계획만 시험할 때.
- **자기 위치 추정**: 시뮬레이터에 `--no-map-tf`. 스택의 위치 추정기가 `/scan`(또는 `/livox/lidar`), `/vesc/odom`, `/imu/data`로
  `map → base_link`를 낸다. 스택이 `/car_state/odom`에 자기 추정을 내면 참값을 `--odom-topic /sim/truth/odom`처럼 옮겨
  채점에만 쓴다(`ur-isaac stack race`가 이렇게 한다).

## 4. 스택 쪽에서 끌 것: 자체 시뮬레이터

스택에 2D 시뮬레이터(`gym_bridge`, `f1tenth_gym_ros` 등)가 있으면 반드시 끈다. 같은 토픽과 TF를 내서 둘이 싸운다.
racestack은 launch 인자 `sim_backend:=isaac`(`race_sim.launch.xml`, `race_sim_slam.launch.xml`)로 `gym_bridge`와 짝 노드를
띄우지 않는다. racestack은 gym 출력을 `/scan_raw`로 받고 자기 노드(`scan_overlay`)가 `/scan`을 내며, 리셋은
`/sim/initialpose`로 받으므로 시뮬레이터에 `--scan-topic /scan_raw --initialpose-topic /sim/initialpose`를 준다.

## 5. 같은 지도

시뮬레이터의 벽·덕트와 스택의 지도는 같은 장소여야 한다.

- 지도 파일로 트랙을 만들 때: 시뮬레이터 `--map <스택 지도.yaml>`(점유 칸을 0.3 m 벽으로 세움)과 스택의 map_server가 같은 파일.
  출발점은 `--start x,y,yaw`(map 좌표, 스택의 레이스라인 위).
- 덕트 트랙(`--track`)일 때: 세상은 홀 좌표계 F. 스택이 자기 SLAM으로 만든 지도를 쓰면 그 지도 좌표는 F와 다르다(출발 자세 근처,
  0.7~0.9 m·5.5° 어긋난 예). 시뮬레이터에는 `--map <스택 지도.yaml>`(`/map`으로 그 지도를 냄) 또는 `--no-map-publish`(스택의
  map_server가 `/map`)를 준다. 참값은 F 좌표이므로 채점할 때 맞춰야 한다(`scripts/fullstack/analyze_fullstack.py`).

## 6. 시각

- 기본 `--time wall`: 메시지 시각 = 시작 순간의 벽시계 + 그 스텝의 시뮬레이션 시각, 실시간에 맞춰 돈다. 스택은 `use_sim_time`을
  끈 채(기본) 쓴다. 0.25 s(`--max-stamp-lag`)보다 뒤처지면 시각이 앞으로 건너뛴다(`summary.json`의 `stamps.jumps`).
- `--time sim`: 시뮬레이션 시각과 `/clock`. 받는 노드가 모두 `use_sim_time:=true`여야 한다. racestack의 Rust 노드는 `/clock`을 못
  쓰므로 racestack에는 `--time wall`.
- 잰 실시간 비율: 다른 작업이 없을 때 0.995~1.000(O3 차, 라이다 둘 + IMU). 다른 프로젝트의 14-워커 작업이 돌 때 0.11~0.19,
  카메라를 켜면 0.66~0.71, 2026-11-24 베타 시험(부하 5~20)에서 0.33~1.0. 실시간이 안 되면 스택의 시간 가정(제어 주기,
  명령 0.25 s 시한, 스캔 시각)이 어긋나므로, 스택 시험 전에 `uptime`과 상태 줄의 `rtf`를 본다.

## 7. 점검표

1. 같은 `ROS_DOMAIN_ID`(시뮬레이터 `--domain`, 데모 기본 97), `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. Docker면 `--network host --ipc host`.
2. 스택의 자체 시뮬레이터를 껐다(racestack: `sim_backend:=isaac`).
3. 스택의 최종 명령이 `AckermannDriveStamped`로 `/vesc/ackermann_cmd`(또는 `--drive-topic`)에, 0.25 s보다 짧은 간격으로 나온다.
4. 위치를 누가 내는지 정했다: 참값이면 그대로, 자기 추정이면 `--no-map-tf`(+ 필요하면 `--odom-topic`으로 참값을 옮김).
5. `base_link`(뒤 차축 가운데)와 센서 frame 이름이 스택의 것과 같다. 스택이 `base_link → laser`를 내면 `--no-laser-tf`.
6. 스캔을 가공하는 노드가 있으면 `--scan-topic /scan_raw`. 리셋 토픽 이름(`--initialpose-topic`)을 맞췄다.
7. 지도: 같은 파일(또는 `--no-map-publish`), 출발점이 레이스라인 위.
8. 시각: `--time wall` + `use_sim_time:=false`. 상태 줄의 `rtf`가 1 가까이.
9. 확인: `ros2 topic hz /vesc/ackermann_cmd`가 스택의 제어 주기로 나오고, 시뮬레이터 상태 줄의 `cmds=`가 늘고 `cmd=(...,fresh)`.
