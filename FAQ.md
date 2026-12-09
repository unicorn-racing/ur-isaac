# FAQ

**Q. ROS 2를 설치해야 하나?**
아니다. 시뮬레이터는 Isaac Sim에 들어 있는 ROS 2 Jazzy(rclpy, CycloneDDS, 흔한 메시지, ackermann_msgs)로 토픽을 낸다.
다른 노드(스택, RViz, `ros2 bag`)는 Docker 이미지나 다른 기계의 ROS 2 Jazzy로 돌리고 같은 `ROS_DOMAIN_ID`와
`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`를 쓴다. 셸에 시스템 ROS 2를 `source`해 두었으면 시뮬레이터가 그것을 쓰므로,
깨끗한 셸에서 돌리는 것이 안전하다(`ur-isaac check`가 경고한다).

**Q. `ur-isaac check`에서 `[FAIL] assets`가 나온다.**
`ur-isaac fetch-assets <릴리스 폴더>`를 다시 한다. 에셋을 다른 곳에 두었으면 `export UR_ISAAC_ASSETS=<폴더>` 또는
`~/.config/ur-isaac/config.yaml`에 `assets: <폴더>`. 체크섬이 안 맞으면 파일이 바뀐 것이니 다시 받는다.

**Q. `[WARN] Docker`, `[WARN] RACESTACK`가 나온다.**
스택을 붙일 때(`ur-isaac stack`)만 필요하다. 데모와 내 노드 연결에는 상관없다. `RACESTACK` 아래 줄에 `folder is named ...`, `no unicorn-racing-stack/ next to it`가 나오면 폴더 배치가 틀린 것이다(TUTORIAL 2-2: `unicorn-rs`와 옆의 `unicorn-racing-stack`, 둘 다 진짜 폴더). Docker가 sudo를 요구하면 관리자에게
docker 그룹에 넣어 달라고 한다(이 저장소는 sudo를 쓰지 않는다).

**Q. 데모가 `[ros2_sim] ready`까지 오래 걸린다.**
첫 실행은 셰이더를 만드느라 1~5분 걸린다(KNOWN_ISSUES). 그 뒤에도 오래 걸리면 `ur-isaac-runs/<런>/sim.log`를 본다.

**Q. `rtf`가 1보다 많이 작다.**
다른 작업이 CPU를 쓰고 있다(`uptime`, `top`). 데모 결과(경로, 랩)는 같지만 오래 걸린다. 스택을 붙일 때는 실시간이 필요하다.

**Q. 차가 덕트에 부딪힌다.**
`--speed`를 낮추거나(`ur-isaac demo --speed 1.5`), 내 트랙이면 `ur-isaac layout`의 검사 결과(`half_lane_min_m`,
`start_clearance_m`)를 본다. 모서리 반지름이 작으면 순수추종이 안쪽을 깎는다.

**Q. 창으로 보고 싶다.**
`ur-isaac demo -- --viz kit`. 화면이 있는 곳(원격이면 데스크톱 세션)에서만 된다.

**Q. 결과는 어디에 남나?**
명령을 친 폴더 아래 `ur-isaac-runs/<종류>-<날짜-시각>/`: `summary.json`(시간, 거리, 랩, 접촉, 설정 전부), `trace.csv`
(20 Hz 참 자세와 명령), `demo.npz`(오도메트리, 2D 스캔, IMU), `topview.gif/png`, `sim.log`. `--out <폴더>`로 바꾼다.

**Q. 좌표계는?**
`/car_state/odom`, `/tf`의 `map`은 홀 바닥 좌표계 F(z = 0이 바닥)다. `base_link`는 실차의 ROS 기준점(뒤 차축 가운데)이다.
`--imu-frame car`(데모 기본)이면 `/imu/data`가 실차 IMU처럼 x가 뒤를 본다.

**Q. 실차와 얼마나 같나?**
맞춤에 쓰지 않은 실차 주행에서 명령만 넣고 1초 굴린 위치 어긋남이 O3 F로 0.110 m(느림) / 0.231 m(빠름)이다. 실차끼리의
바닥이 0.024 m이므로 아직 차이가 있다. 다른 날 기록에서는 차이가 2배 넘게 컸다(조향 0점이 날마다 바뀜). 자세한 것은
`docs/o3_slip.md`, 비공개 `sim2real`의 `docs/validation.md`.

**Q. 내 차(다른 센서 배치, 다른 차대)로 바꿀 수 있나?**
차의 설정(치수, 구동기, 센서 모델과 만드는 함수)은 `ur_isaac/vehicles/UNICORN_5.py`(가벼운 차대는 `UNICORN_light.py`)에,
차와 센서의 USD는 에셋 묶음의 `car/`(`sim-assets`)에 있다. 센서 장착 위치(`LASER_MOUNT`, `LIVOX_MOUNT`, `IMU_MOUNT`)는
그 파일의 값이다. 0.1.1-beta에서 차 종류를 고르는 옵션은
`--chassis dw|light` 하나뿐이다.

**Q. 문제를 알리고 싶다.**
`ur-isaac check` 출력과 `ur-isaac-runs/<런>/sim.log`, `summary.json`을 함께 보낸다.
