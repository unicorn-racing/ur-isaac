# 알려진 문제 (0.1.1-beta)

수치는 연구실 장비(RTX 4080 SUPER 16 GB, 다른 프로젝트와 함께 씀)에서 2026-11-23~24에 잰 것이다.

## 성능과 자원

- **GPU 메모리.** 16 GB GPU에서 확인했다. 데모(라이다 둘 + IMU, 카메라 없음)는 GPU를 조금만 쓰지만, 카메라를 켜면
  Isaac이 RTX 렌더러를 띄워 한 프로세스가 4.8~5.5 GB를 쓴다. 다른 GPU 작업(학습 등)이 있으면 `PhysX GPU Create Stream fail`,
  `CUDA error: out of memory`로 시작하지 못한다. `racing-sim check`가 빈 메모리를 알려 준다. Isaac 프로세스는 한 번에 하나만 띄운다.
- **실시간이 안 나오는 경우 (CPU 경합).** 차 한 대는 PhysX를 CPU로 돌린다(그쪽이 GPU보다 4배 빠름). 다른 작업이 CPU를 많이
  쓰면 모든 부분이 함께 느려진다. 2026-11-24에 다른 프로젝트의 14-워커 작업이 돌 때 실시간 비율(rtf)이 0.11~0.19였고,
  GPU 물리, 코어 고정(`SIM_CPUS`), 스레드 제한, nice로도 나아지지 않았다. 그 작업을 멈추자 0.995~1.000으로 돌아왔다.
  같은 날 베타 시험에서도 부하 20 안팎일 때 데모의 rtf가 0.33~0.35였다(부하 5일 때 0.64~1.0).
  데모는 실시간이 아니어도 결과가 같지만(시뮬레이션 시간으로 돈다), 스택을 붙일 때는 실시간이 필요하다. 시작 전에 `uptime`을 본다.
- **카메라를 켜면 실시간이 안 된다.** O3 차 + 카메라로 rtf 0.66~0.71. 스택에 카메라가 필요 없으면 끈다(데모 기본은 꺼짐).
- **첫 실행이 느리다.** 처음, 그리고 렌더 설정을 바꾼 뒤 첫 실행은 RTX 셰이더를 만드느라 시작까지 1~5분 걸린다. 두 번째부터 10초 안팎.
- **설치 크기.** Isaac Sim wheel만 20 GB가 넘는다(내려받기 5.5 GB짜리 묶음 포함). 디스크 40 GB를 비워 둔다.

## 화면과 렌더

- **관절 차가 RTX 카메라에 안 보인다.** RacingSim 장면에서 PhysX 관절 차는 따로 놓은 RTX 카메라(추적 카메라 등)에 찍히지 않는다.
  차에 단 카메라의 영상(앞 시야)에는 영향이 없다. 영상이 필요하면 기록한 자세를 다시 놓고 물리 없는 차 사본을 그리는
  `scripts/fullstack/replay_viz.py`를 쓴다(README의 GIF가 그렇게 만든 것). 데모의 `topview.gif`는 렌더가 아니라 그래프다.
- **RTX "device lost".** 같은 프로세스에서 RTX 렌더를 두 번째로 할 때 "device lost"로 죽은 적이 있다(원인 모름). 프로세스를 다시 띄우면 된다.
- **창(`--viz kit`)은 화면이 있는 곳에서만.** SSH로 접속했으면 창 없이(기본) 돌리고 결과 GIF를 본다.
- **덕트의 겉모습.** 시뮬레이터의 덕트는 노란 천에 검은 고리 무늬이고, 실제 홀의 덕트는 회색이다. 라이다에는 영향이 없다.

## 트랙과 월드

- **덕트는 움직이지 않는다.** 정적 덕트라 부딪혀도 밀리거나 휘지 않는다(실제 덕트는 밀린다). 접촉은 "차 몸체가 덕트 바닥
  윤곽에서 5 cm 안"으로 센다(`summary.json`의 `wall_contacts`).
- **대칭 트랙과 SLAM.** 타원 트랙은 거의 대칭이라, 날것의 SLAM 지도(pgm)로 위치를 추정하면 닮은 자리로 뛸 수 있다. 2026-11-16
  빌드로 스택 런 세 번 중 두 번이 첫 한두 랩에 같은 굽이 출구에서 바깥 덕트에 닿았다(위치 보정 직후). 지금 소스로 빌드한
  `slam_node`(TUTORIAL 2-2대로 새로 빌드하면 이것)는 지도 만들기에서 `.pbstream`을 쓰고, `racing-sim stack all`은 그것으로 위치를
  추정한다. 그렇게 하면 재위치 탐색이 런마다 수십 번에서 0~3번으로 줄고, 타원 세 런과 비대칭 트랙 여섯 런 모두 접촉이 없었다
  (2026-11-24, `docs/fullstack_sim.md`).
- **SLAM 지도 좌표는 차의 출발 자세가 아니다.** 스택 SLAM 지도의 원점이 참 출발 자세에서 0.7~0.9 m, 5.5° 어긋난다.
  `racing-sim stack`은 SLAM 자세가 1 m 안에 들어올 때까지만 `/initialpose`를 보낸다(계속 보내면 스캔 맞춤과 싸워 덕트에 부딪혔다).
- **홀은 v2(커튼 닫힘) 하나.** 홀 v1, 커튼 열림, 사람과 책상, 바닥의 높낮이(as-mapped)는 들어 있지 않다.

## 스택(racestack)과의 연결

- **옛 `slam_node` 빌드.** 연구실에서 쓰는 빌드(2026-11-16)는 IMU를 켜고 지도를 만들면 지도를 내지 않고(`no map yet`)
  `.pbstream`도 쓰지 않는다. 그래서 지도 만들기의 기본은 IMU 없음(`imu_topic ""`; 켜려면 `MAP_IMU=1`)이고, `.pbstream`이 없으면
  레이스는 날것의 SLAM 지도로 위치를 추정한다. 지금 소스(racestack fc0db53)로 빌드하면 둘 다 된다(2026-11-24 확인). racestack 폴더를
  건드리지 않고 따로 빌드하려면 `scripts/fullstack/build_slam_node.sh`와 `SLAM_BUILD`를 쓴다.
- **지도 정리가 필요하다.** 날것의 SLAM 지도는 플래너가 거부한다(닫힌 빈 영역이 아님). `make_stack_map.py --clean component`가
  출발점을 품은 빈 영역만 남기고 1 m²보다 작은 구멍을 메운다.
- **속도.** 스택은 속도 × 0.4로 돈다(랩 20~21 s). 원래 속도에서는 확인하지 않았다.
- **시뮬레이터가 스택보다 조금 늦게 멈춘다.** 그 사이에 난 접촉(차가 미끄러져 가는 중)은 레이스 접촉이 아니다.
- **racestack의 폴더 배치.** racestack은 `unicorn-rs`라는 진짜 폴더에, 원래 스택 `unicorn-racing-stack`은 그 옆의 진짜 폴더에
  둬야 빌드된다(`docker/run.sh`가 부모 폴더를 `/work`에 붙이고 `/work/unicorn-rs`, `/work/unicorn-racing-stack`을 쓴다; 심볼릭 링크로
  이름만 맞추면 안 된다). 0.1.1-beta 처음 문서의 `repos-stack.yaml`은 `racestack/`으로 받고 옆 폴더를 받지 않아
  `docker/run.sh ros/install.sh`가 `/work/unicorn-rs/ros/install.sh: No such file or directory`로 멈췄다. 지금 `repos-stack.yaml`은
  두 폴더를 그 배치로 받는다(TUTORIAL 2-2). `racing-sim check`와 `racing-sim stack`이 배치를 확인한다.
- **racestack의 버전.** `docs/repos-stack.yaml`은 racestack `v0.1.0-beta`(dd6b7fa)와 `unicorn-racing-stack` jazzy `8ce1ea5`를 가리킨다.
  2026-11-24에 그 둘을 새 폴더에 받아 TUTORIAL 2-2대로 빌드하고 `racing-sim stack check`로 확인했다(`racing-sim check` 준비됨, `stack check` 25초 주행 명령 1338개 `fresh`, 접촉 0, rtf 0.97).
  같은 새 빌드로 `stack all`도 한 번 돌렸다: 지도 만들기 2바퀴(접촉 0), 지도 정리, 레이스라인 플래너(`target/release/unicorn-globalplan`)는
  됐고, 레이스는 25.3 s에 덕트에 닿아 멈춰 한 바퀴도 못 돌았다(SLAM 위치 RMSE 0.09 m). 이때 다른 Isaac + 스택 실행과 겹쳐 RTF 0.87이었다.
  연구실의 2026-11-16 빌드로도 두 번 중 한 번은 0바퀴였으므로(위의 대칭 타원 문제와 CPU 경합) 새 빌드 탓인지는 가리지 못했다.
  2-4의 "4랩 21.0~21.3 s"는 2026-11-16 빌드로 잰 것이다.

## 설치

- **mimic(모방 학습)과 skrl·sb3·rl-games는 설치하지 않는다.** `install.sh`는 Isaac Lab의 core + newton + rsl-rl + kit 뷰어만 넣는다.
- **`isaaclab.sh` 경고.** 설치 중 `isaaclab.sh is deprecated`가 나온다. Isaac Lab 3.0에서는 그대로 동작한다.
