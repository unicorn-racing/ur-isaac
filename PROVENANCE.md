# 에셋 출처 (PROVENANCE)

이 저장소에 있는 코드가 아닌 파일의 출처다(2026-11-24 확인). 차·센서 USD, Mid-360 스캔 패턴, 홀 트윈은 이 저장소가 아니라
에셋 묶음에 있고, 그 출처는 `sim-assets`의 `PROVENANCE.md`에 있다. 라이선스 조건은 `NOTICE.md`.

| 파일 | 무엇 | 분류 | 출처와 근거 |
|---|---|---|---|
| `ur_isaac/worlds/duct/textures/weave_normal.png`, `weave_rough.png` | 덕트 천 무늬(노멀, 거칠기) | 우리가 만듦 (절차적) | 연구실 `duct_sim` 저장소의 `tools/make_weave.py`(duct_sim 커밋 a654d8c). 기본 인자로 다시 돌리면 바이트까지 같다 |
| `ur_isaac/worlds/duct/layouts/hall_oval_v1.yaml`, `hall_oval_v1.track.json` | 덕트 타원 트랙 배치 | 우리가 만듦 | `scripts/duct/make_oval_layout.py`(json의 `generator` 항목). json 형식은 duct_sim planner 형식 |
| `ur_isaac/params/vehicle_params.yaml`, `vehicle_params_v2.yaml` | 실차 기록으로 맞춘 차량 값 | 우리가 만듦 | `sim2real`의 `sysid/export.py`, `export_v2.py` 출력(`sysid/publish_params.py`로 옮김) |
| `config/stack/controller.yaml`, `state_machine_params.yaml` | 스택에 넘기는 제어기·상태 기계 값 | 우리가 만듦 | 실차 설정에서 가져와 낮은 속도에 맞춘 값(2026-11-23 닫힌 고리 시험) |
| `config/rviz/racing_sim.rviz` | RViz 화면 설정 | 우리가 만듦 | 이 저장소에서 씀. 경로 없음 |
| `docs/img/demo_topview.gif`, `fullstack_side_by_side.gif`, `hall_overview.png`, `rviz_demo.png` | 데모·스택 그림, 홀 렌더, RViz 화면 | 우리가 만듦 | 이 시뮬레이터의 스크립트(`ur-isaac demo`, `scripts/fullstack/`, Isaac RTX 렌더, RViz 캡처). PNG 글자·EXIF, GIF 주석 없음. 사람 없음 |
