# OpticalFX — Статус разработки и R&D

> **Инструкция для агента:** бери в работу только текущую активную незакрытую задачу (`[ ]`). Весь этап RND-001 — RND-014 реализован и проверен в `rnd/RND-001-highlight-extraction/` (Python 3.14 + NumPy + OpenCL). Не переписывай Python-прототипы без явного запроса.

---

## R&D Prototypes (`rnd/RND-001-highlight-extraction/`) — ЗАВЕРШЕНО (P0–P4)

- [x] **RND-001: HDR Highlight Extraction** — ACEScg (AP1) и Rec.709, `smoothstep`, сохранение знаков и HDR, CPU + OpenCL.
- [x] **RND-002 / RND-003: Aperture Geometry & Geometric PSF** — круг и 3–16 лепестков, `rotation`, `roundness`, 8×8 subpixel coverage, единичная нормализация, радиус 0–16 px (`render_bokeh` / `render_bokeh_cpu`).
- [x] **RND-004: Cat-eye Field Model** — пересечение диафрагмы и сдвигаемого зрачка (предел 0.6R), сетка 5×5 на GPU с билинейной интерполяцией (`benchmark-cat-eye-rtx3050.json`).
- [x] **RND-005: Defocus / CoC** — знаковый радиус тонкой линзы, единицы глубины, `+inf`/NaN/clipping (`circle_of_confusion` / `circle_of_confusion_cpu`).
- [x] **RND-006: Image-driven Bokeh & Depth Composite** — слои `near`/`far`, Z-окклюзия с `depth_tolerance_m`, энергетический композитинг (`render_depth_bokeh`, `render_depth_composite`).
- [x] **RND-007: Spatially Varying PSF** — сравнение прямой растеризации, ближайшей зоны 5×5 и билинейной интерполяции 5×5 и 9×9 (`benchmark-spatial-psf-rtx3050.json`).
- [x] **RND-008: Lens Flare Ghosts** — геометрические ghosts по оси `center + factor * (source - center)`, поддержка off-screen источников (`render_ghosts`).
- [x] **RND-009: Diffraction & Streaks** — дифракционные лучи по нормалям лепестков (сверено с `|FFT|²`) и anamorphic streaks (`render_diffraction`).
- [x] **RND-010: Lens Distortion** — Brown–Conrady (`distort`/`undistort`), `anamorphic`, Custom STMap, два порядка рендера (`before_flare` / `after_flare`).
- [x] **RND-011: Chromatic Aberration & Spectral Bands** — поперечная/продольная RGB-аберрация (`apply_chromatic`) и многополосный спектральный рендер (`render_spectral`).
- [x] **RND-012: Lens Profile Matching** — калибровка профилей reflections (`fit_ghost_profile`) и bokeh/cat-eye (`fit_bokeh_profile`) с экспортом/импортом JSON.
- [x] **RND-013: CPU/GPU Parity** — 92 сценария в `validate_parity.py` (включая HDR до `10^10` и темпоральные серии), отчёт `validation-parity-rtx3050.json`.
- [x] **RND-014: Tiled Rendering, Streaming & PSF Cache** — выходные тайлы и ROI (`render_bokeh_tiled`), потоковые входные тайлы с halo (`render_bokeh_streamed`, `render_depth_composite_streamed`), кэш PSF (`bokeh_cache_info`) и `RenderAborted`.

---

## PHASE 0 & PHASE 1 — Standalone Prototype (Python/OpenCL)
- [x] Математическая спецификация, CPU-эталоны, сквозной GPU-путь (OpenCL), EXR/линейный ACEScg пайплайн и бенчмарки на RTX 3050.
- [x] **Phase 0 Gate (C++ / OFX):** Закрыть технические вопросы в `docs/OPEN_QUESTIONS.md` перед переносом на C++ (версия OpenFX SDK, NukeX 16, выбор GPU API для NukeX, Nuke Camera Adapter, C++ стандарт и зависимости).

---

## PHASE 2 — NukeX OFX Probe (СЛЕДУЮЩИЙ ЭТАП)
- [x] Развернуть структуру C++ проекта (`core/`, `render/`, `plugins/ofx/`, `plugins/nuke/`, `CMakeLists.txt`).
- [x] Собрать минимальный тестовый `.ofx.bundle` и инструкцию ручной установки в NukeX 16. Сборка воспроизводится через `CMakePresets.json` (`cmake --preset vs` → `cmake --build --preset vs-release`), CRT статическая, редистрибутив на машине хоста не требуется; `ctest` проверяет экспорт `OfxGetNumberOfPlugins` и `OfxGetPlugin`.
- [ ] Проверить загрузку узла в NukeX, доступный GPU API, передачу буферов и накладные расходы CPU↔GPU. Probe уже измеряет это и публикует результат в параметре `probeReport` — остался ручной прогон на машине с NukeX 16.
- [ ] Проверить механизм передачи данных 3D-камеры NukeX в ядро. Probe принимает параметры `cameraFov`, `cameraFocusDistance`, `cameraSource` и выводит их в отчёт — осталось проверить их заполнение из адаптера NukeX.

---

## PHASE 3 — Production C++ Core (`core/` и `render/`)
- [ ] Перенести проверенные алгоритмы из `rnd/RND-001-highlight-extraction/` в C++ ядро (`core/flare/`, `core/bokeh/`, `core/camera/`, `core/lens/`, `core/color/`).
- [ ] Реализовать производственный `render/` (`Memory Manager`, `Render Cache` с dirty flags, `Tile Processing`, `ROI/RoD`, `Thread Safety`, `Abort`).
- [ ] Настроить C++ unit- и visual-regression тесты (сверка с референсами из `rnd/`).

---

## PHASE 4 — OFX Plugin & MVP Release (`plugins/ofx/`, `plugins/nuke/`)
- [ ] Реализовать полноценный OFX-узел и маппинг параметров MVP (раздел 13 спецификации).
- [ ] Провести ручную установку и приёмку в NukeX 16 (контрольная сцена, Preview/Final, VRAM, стабильность).

---

## PHASE 5–8 — Post-MVP
- [ ] **Phase 5:** Advanced Optical System (Atmosphere/Halation, Lens Breathing, Physical Filters).
- [ ] **Phase 6:** Performance Tuning (Adaptive Quality: Interactive/Preview/Final, бенчмарки 1080p → 8K).
- [ ] **Phase 7:** Designer & UX (Flare/Bokeh Designer, Viewer Overlays, Preset Browser, A/B Comparison, AI Flare Assistant).
- [ ] **Phase 8:** Production Validation (Windows / Linux / macOS, полная визуальная регрессия).
