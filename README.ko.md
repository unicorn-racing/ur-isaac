<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">UR-Isaac · ur-isaac</h1>

<p align="center"><b>The UNICORN race car in Isaac Sim: real sensors, a car fitted to real driving, the lab hall as a digital twin</b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <img alt="Isaac Sim: 6.2" src="https://img.shields.io/badge/Isaac%20Sim-6.2-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="Isaac Lab: 3.0" src="https://img.shields.io/badge/Isaac%20Lab-3.0-76B900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="ROS 2: Jazzy" src="https://img.shields.io/badge/ROS%202-Jazzy-22314E?style=flat-square&logo=ros&logoColor=white">
  <img alt="version: 0.1.1-beta" src="https://img.shields.io/badge/version-0.1.1--beta-6E8BFF?style=flat-square">
</p>

<p align="center"><a href="README.md">English</a> · <b>한국어</b></p>

<p align="center"><sub><a href="https://github.com/unicorn-racing/racestack">racestack</a> · <a href="https://github.com/unicorn-racing/pitwall">pitwall</a> · <a href="https://github.com/unicorn-racing/lidar2d-slam">lidar2d-slam</a> · <b>sim-isaac</b> · <a href="https://github.com/unicorn-racing/sim-assets">sim-assets</a> · <a href="https://github.com/unicorn-racing/sim2real">sim2real</a> · <a href="https://github.com/unicorn-racing/docs">docs</a></sub></p>

<p align="center">
  <img src="docs/img/fullstack_side_by_side.gif" alt="Isaac RTX view and the lidar seen by the stack" width="100%">
</p>

<table>
<tr>
<td width="33%" valign="top">

**🏁 One command**<br>
<code>ur-isaac demo</code>: hall twin, duct track and the fitted car, driving in a minute after install.

</td>
<td width="33%" valign="top">

**📡 Real sensors**<br>
Hokuyo 2D lidar, Livox Mid-360 scan pattern, IMU and camera on ROS 2 topics, as on the car.

</td>
<td width="33%" valign="top">

**🔌 Any stack**<br>
Plug racestack (or your own) over ROS 2; the contract is in <code>docs/STACK_CONTRACT.md</code>.

</td>
</tr>
</table>

<!-- ur-header:end -->


1:10 자율주행 레이싱카(UNICORN)를 Isaac Sim 6.2 + Isaac Lab 3.0 안에서 실차와 같은 센서(Hokuyo 2D 라이다,
Livox Mid-360, IMU, 카메라)로 달리게 하는 시뮬레이터다. 실험 홀의 디지털 트윈(홀 v2) 안에 덕트로 트랙을 깔고, 실차
주행 기록으로 맞춘 차(O3 변형 F: 타이어, 구동계, 조향 서보)를 올린다. 센서 데이터와 주행 명령은 ROS 2 토픽으로 오가므로,
실차에서 쓰는 레이싱 스택(`racestack`, Docker)을 고치지 않고 그대로 붙일 수 있다. 호스트에 ROS를 설치하지 않아도 된다
(Isaac Sim에 들어 있는 ROS 2 Jazzy를 쓴다).


*스택(racestack)이 자기 SLAM 지도와 위치 추정으로 덕트 타원을 도는 장면. 왼쪽은 Isaac RTX, 오른쪽은 2D 라이다(빨강)와
Mid-360(색)을 SLAM 지도 위에 그린 것.*

## 설치와 실행

### 에이전트로

코딩 에이전트(Claude Code, Codex, Gemini CLI 등)에 아래를 붙여 넣는다.

```text
https://github.com/unicorn-racing/ur-isaac 을 받고 README.ko.md를 읽은 뒤, "설치와 실행 → 직접"을 따라 이 컴퓨터에 설치하라.
`ur-isaac check`와 `ur-isaac demo`로 확인하라. sudo를 쓰기 전에는 먼저 물어보라.
```

에이전트는 저장소를 받고, "직접"에 걸린 QUICKSTART를 따라 설치한 뒤 위의 두 명령을 돌린다.
끝나면 `ur-isaac check`의 결과와 데모 결과 폴더(`topview.gif`, `summary.json`)를 직접 본다.

### 직접

설치와 첫 주행은 [unicorn-racing/docs의 QUICKSTART](https://github.com/unicorn-racing/docs/blob/main/QUICKSTART.md)를 따른다.
이미 설치했다면:

```bash
conda activate ur-isaac
ur-isaac check            # 환경 점검
ur-isaac demo             # 홀 + 덕트 타원 + O3 F 차, 내장 순수추종으로 60초 (스택 없이)
```

0.2 전에(`racing-sim`일 때) 설치했다면: 옛 conda 환경 `racing-sim`, 명령 `racing-sim`, `import unicorn_sim`, `RACING_SIM_ASSETS`,
폴더 `~/.config/racing-sim`, `~/.local/share/racing-sim`은 한 릴리스 동안 그대로 된다. 받은 뒤 이 폴더에서 한 번
`pip uninstall -y unicorn-sim && pip install -e .`를 한다(CHANGELOG 0.2.0).

## 명령 `ur-isaac`

| 명령 | 하는 일 |
|---|---|
| `ur-isaac check [--sim]` | GPU·드라이버, VRAM(12 GB 미만이면 경고), Isaac Sim/Lab 버전, Isaac 안의 ROS 2, 에셋 체크섬, Docker, 디스크, CPU 부하. `--sim`은 시뮬레이터를 3초 띄워 본다 |
| `ur-isaac demo [--seconds 60] [--speed 2.0] [--track <배치>] [--record gif,bag] [--camera]` | 내장 순수추종이 트랙 중심선을 따라 달린다. 결과 폴더에 `topview.gif`, `topview.png`, `trace.csv`, `summary.json`, `demo.npz`, (`bag`이면) ROS 2 bag |
| `ur-isaac layout <배치.yaml> [--no-demo]` | 트랙 배치를 검사(닫힌 덕트, 차선 폭, 출발점, 홀 벽·물체와의 거리)하고 위에서 본 그림을 그린 뒤 그 트랙으로 데모를 돌린다 |
| `ur-isaac stack <check\|map\|race\|all> <결과 폴더>` | 레이싱 스택(racestack, Docker)을 시뮬레이터에 붙인다. `all`은 지도 만들기 → 레이스라인 → 자기 위치 추정으로 레이스까지 (`docs/fullstack_sim.md`) |
| `ur-isaac fetch-assets <릴리스 폴더>` | 에셋 묶음(`sim-assets-0.1.1-beta.tar.zst`)을 복사, 체크섬 확인, 풀기 |

`--` 뒤에 쓴 인자는 시뮬레이터(`scripts/ros2_sim.py`)에 그대로 간다. 예: `ur-isaac demo -- --viz kit`(창 띄우기).

## 문서

- [TUTORIAL.md](TUTORIAL.md): 1부 시뮬레이터 세팅과 ROS 연동(토픽 확인, RViz, 트랙, 센서·차 설정, bag), 2부 스택 연결(racestack 예)
- [docs/STACK_CONTRACT.md](docs/STACK_CONTRACT.md): 다른 스택을 붙일 때의 계약(토픽, 주기, frame, 명령 시한, 시각, 점검표)
- RViz 설정: `config/rviz/racing_sim.rviz`
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md), [FAQ.md](FAQ.md), [CHANGELOG.md](CHANGELOG.md), [NOTICE.md](NOTICE.md)(라이선스와 출처)
- 깊은 내용(영어): `docs/ros2_bridge.md`(토픽, 센서 모델, 시각), `docs/fullstack_sim.md`(스택 전체), `docs/o3_tire_forces.md`,
  `docs/o3_slip.md`, `docs/o3_fast.md`(O3 차), `ur_isaac/worlds/duct/README.md`(덕트 트랙)

## 구성

```
sim/
├── install.sh                 # conda 환경 + Isaac Sim 6.2.0 + Isaac Lab v3.0.0 + 이 저장소
├── ur_isaac/
│   ├── cli.py, check_env.py   # ur-isaac 명령
│   ├── sim/                   # RacingSim (차, 센서, 트랙), O3 타이어·조향 모듈, IMU 잡음, 단일 트랙 모델
│   ├── vehicles/              # 차 UNICORN_5 (SRC_dw 차대)와 UNICORN_light: 치수, 구동기, 센서 장착과 센서 만드는 함수
│   ├── sensors/               # Mid-360 스캔 패턴 (Isaac Lab 레이 캐스터용)
│   ├── wheel_control.py       # 애커만 바퀴 나누기
│   ├── worlds/map_track.py    # 지도(png + yaml) → 벽 메시, 바닥 타일
│   ├── params/                # 실차로 맞춘 차량 값 (vehicle_params*.yaml, sim2real/sysid의 결과)
│   ├── worlds/hall/           # 홀·방 트윈을 장면에 넣기 (--world hall_v2, room_i104)
│   ├── worlds/duct/           # 정적 덕트 트랙: 배치 형식, 메시, 충돌체, 지도 (--track)
│   ├── ros2.py                # Isaac 안의 ROS 2로 토픽 내보내기
│   ├── demo.py, preview.py    # 내장 순수추종, 녹화(GIF, bag), 위에서 본 그림
│   └── paths.py               # 에셋·스택 위치 (환경 변수 또는 ~/.config/ur-isaac/config.yaml)
├── scripts/ros2_sim.py        # 시뮬레이터 본체 (ROS 2 인터페이스)
├── scripts/check_world.py     # 월드 USD에서 차 몰기 + 2D 스캔 대 실제 지도 (render_world.py: RTX 그림)
├── scripts/fullstack/         # 스택 전체를 붙이는 스크립트
├── scripts/duct/              # 타원 트랙 배치 만들기
└── config/stack/              # 스택에 넘기는 차의 제어기·상태 기계 값
```

필요한 다른 저장소: `sim-assets`(차·센서 USD, Mid-360 스캔 패턴, 홀 트윈; 릴리스 묶음으로 받음). 스택은 [racestack](https://github.com/unicorn-racing/racestack#readme)(선택; `docs/repos-stack.yaml`이 `unicorn-rs/`와 옆의 `unicorn-racing-stack/`으로 받는다. 빌드는 TUTORIAL 2-2).

## 환경 변수

| 변수 | 뜻 | 기본 |
|---|---|---|
| `UR_ISAAC_ASSETS` | 에셋 폴더 | `~/.config/ur-isaac/config.yaml`의 `assets:`, 없으면 `~/.local/share/ur-isaac/assets` |
| `RACESTACK` | 빌드된 racestack 폴더 `unicorn-rs` (옆에 `unicorn-racing-stack`; `ur-isaac stack`, TUTORIAL 2-2). realpath로 푼다 | config의 `racestack:`, 없으면 sim 옆의 `unicorn-rs` |
| `STACK_IMAGE` | 스택의 Docker 이미지 | config의 `stack_image:`, 없으면 `unicorn-rust:jazzy` |
| `UR_ISAAC_ENV` | `install.sh`가 만드는 conda 환경 이름 | `ur-isaac` |
