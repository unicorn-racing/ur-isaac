# 라이선스와 제3자 고지

## 이 저장소

이 저장소의 코드와 문서는 MIT 라이선스다(`LICENSE`, Copyright (c) 2026 UNICORN Racing (HMCLab, UNIST)).
아래 표의 것은 그 원래 라이선스와 저작권 고지를 따른다. 남의 것을 옮긴 파일은 머리말에 출처를 그대로 둔다.
에셋 파일 하나하나의 출처는 `PROVENANCE.md`에 있다.

## 이 저장소에 들어 있는 제3자 것

| 무엇 | 어디에 | 출처 | 라이선스 |
|---|---|---|---|
| 덕트 트랙의 `resample()` (그대로 옮김), 덕트 재질 블록(`_material`, 바꿔 씀), 덕트 색·천 무늬 값, planner `track.json` 형식 | `ur_isaac/worlds/duct/layout.py`, `spawn.py`, `README.md` | 연구실의 `duct_sim` 저장소(flexible_duct_isaac), 커밋 3936853의 `layout.py`, `geometry.py`(`matte_look`), `builder.py` | 같은 연구실의 코드. `duct_sim`에는 라이선스 파일이 없다. 연구실이 이 저장소와 같은 MIT로 내놓는다고 정할 때까지 이 부분은 연구실 저작물로 둔다 |
| 덕트 천 무늬 `weave_normal.png`, `weave_rough.png` | `ur_isaac/worlds/duct/textures/` | `duct_sim`의 `tools/make_weave.py`가 만든 절차적 그림(기본 인자로 다시 만들면 바이트까지 같음, 2026-11-24) | 위와 같음 |
| Mid-360 스캔 패턴 읽는 코드 | `ur_isaac/sensors/mid360_pattern.py`, `mid360_pattern_cfg.py` | 연구실이 쓴 코드. 파일 형식 참고: github.com/fratopa/Mid360_simulation_plugin | MIT (이 저장소). 패턴 데이터 자체는 에셋 묶음에 있다(아래) |
| f1tenth_gym 방식의 API·랩 세기 규칙 | `ur_isaac/sim/f110_env.py` | f1tenth_gym (MIT)의 인터페이스를 torch로 새로 씀. 코드는 옮기지 않음 | MIT (이 저장소) |

## 설치할 때 받는 것 (저장소에 없음)

| 무엇 | 받는 곳 | 라이선스 |
|---|---|---|
| Isaac Sim 6.2.0 | pip (`pypi.nvidia.com`) | NVIDIA Isaac Sim / Omniverse 라이선스(EULA). 첫 실행 때 동의(`OMNI_KIT_ACCEPT_EULA=YES`). 각자 NVIDIA에서 받는다 |
| Isaac Lab 3.0.0 | `git clone github.com/isaac-sim/IsaacLab` (tag v3.0.0) | BSD-3-Clause (`LICENSE`). 하위 모듈 mimic은 `LICENSE-mimic`(설치하지 않음) |
| ROS 2 Jazzy (Isaac Sim 안) | Isaac Sim에 들어 있음 | Apache-2.0 등 |
| Python 패키지 numpy, scipy, matplotlib, pillow, pandas, pyyaml, rosbags | pip | 각자의 라이선스 (BSD, PSF, MIT, Apache-2.0 등) |

## 에셋 묶음(`sim-assets`)의 제3자 것

차·센서 USD와 Mid-360 스캔 패턴은 이 저장소가 아니라 에셋 묶음에 있다. 그 고지는 `sim-assets`의 `NOTICE.md`를 본다.
요약: Mid-360 스캔 패턴은 Livox의 MIT 데이터, 카메라(SENSING)·Mid-360 외형(Livox)·NUC 외형(ASUS) 메시는 제조사가 공개한
CAD에서 바꾼 것이다(재배포 조건은 `sim-assets/NOTICE.md`).

## 그림

`docs/img/`는 이 시뮬레이터로 만든 렌더, 그래프, RViz 화면이다. 사람이나 얼굴은 없다. MIT (이 저장소).
