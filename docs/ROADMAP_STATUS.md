# OpticalFX — Статус разработки и R&D

> **Инструкция для агента:** бери в работу только текущую активную незакрытую задачу (`[ ]`). Весь этап RND-001 — RND-014 реализован и проверен в `rnd/RND-001-highlight-extraction/` (Python 3.14 + NumPy + OpenCL). Не переписывай Python-прототипы без явного запроса.
>
> **Текущая активная задача: P3-12** — C++ OpenCL-бэкенд ядра. P3-9 завершён: подбор отражений и фиксированного боке, численная сверка с NumPy, версионированный JSON и проверка сохранения/загрузки. P2-4 ждёт адаптер камеры.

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
- [x] **Phase 0 Gate (C++ / OFX):** Закрыть технические вопросы в `docs/OPEN_QUESTIONS.md` перед переносом на C++ (версия OpenFX SDK, NukeX 17.1v2, выбор GPU API для NukeX, Nuke Camera Adapter, C++ стандарт и зависимости).

---

## PHASE 2 — NukeX OFX Probe (частично закрыто)
- [x] Развернуть структуру C++ проекта (`core/`, `render/`, `plugins/ofx/`, `plugins/nuke/`, `CMakeLists.txt`).
- [x] Собрать минимальный тестовый `.ofx.bundle` и инструкцию ручной установки в NukeX 17.1v2. Сборка воспроизводится через `CMakePresets.json` (`cmake --preset vs` → `cmake --build --preset vs-release`), CRT статическая, редистрибутив на машине хоста не требуется; `ctest` проверяет экспорт `OfxGetNumberOfPlugins` и `OfxGetPlugin`.
- [x] **P2-3:** Проверены загрузка и рендер Probe в NukeX 17.1v2 на Kubuntu 24.04. `host_smoke_test.py`: `PASS`, 12 RGBA-сэмплов, максимальная ошибка 0.0. Отчёт Probe подтверждает OpenCL на NVIDIA GeForce RTX 2080 Ti (драйвер 580.196.07), создание буфера 6.3 MB, запись 0.902 ms, чтение 0.869 ms и полный обмен 7.49 GB/s для этого буфера. Значение `host OFX API: 0` не подтверждает версию API и требует отдельной проверки диагностики.
- [ ] **P2-4 (ожидает Nuke Camera Adapter):** Проверить механизм передачи данных 3D-камеры NukeX в ядро. Отчёт пользователя подтвердил чтение параметров Probe (`cameraFov=47.250`, `cameraFocusDistance=3.750`, `cameraSource="OpticalFXSmokeCamera"`), но эти контрольные значения задаёт `host_smoke_test.py`; получение параметров из настоящей 3D-камеры ещё не реализовано и не проверено.

---

## PHASE 3 — Production C++ Core (`core/` и `render/`) — АКТИВНАЯ ФАЗА

Phase 3 не зависит от хоста NukeX, поэтому идёт параллельно с заблокированными пунктами Phase 2. Каждый пункт — одна сессия. Общий критерий приёмки всех пунктов: результат C++ совпадает с эталоном NumPy из `rnd/RND-001-highlight-extraction/` в пределах явно заявленной погрешности, тест лежит рядом с реализацией, `core/` не зависит от OpenFX и Nuke.

- [x] **P3-1: каркас `core/` и тестовая инфраструктура.** `core/` — статическая библиотека `opticalfx_core` с общими примитивами в `core/common/` (`Vec2`, `Vec3`, `RectI` с исключающими верхними границами, `ImageView` над буфером 32-bit float RGBA). `core/tests/` — набор GoogleTest и guard `core_host_independence`, который роняет сборку при включении host SDK в ядро. Критерий приёмки выполнен: `tools\build.ps1` собирает ядро и прогоняет `ctest` — `opticalfx_probe_exports`, `core_types`, `core_host_independence` зелёные. GoogleTest `v1.17.0` подключён через FetchContent с откатом на `find_package(GTest)`.
- [x] **P3-2: `core/color/` — RND-001.** ACEScg (AP1), яркость, `smoothstep`, маска и выделенный RGB, сохранение знаков и HDR. Критерий приёмки: паритет с эталоном, отдельные случаи для HDR `10^10` и отрицательных каналов.
- [x] **P3-3: `core/bokeh/` — RND-002/003 и RND-007.** Геометрия диафрагмы (3–16 лепестков, `rotation`, `roundness`), покрытие 8×8, нормализация PSF, PSF, меняющаяся по полю. Критерий приёмки: паритет по форме PSF и по суммарной энергии.
- [x] **P3-4: `core/bokeh/` — RND-004.** Cat-eye: пересечение диафрагмы и сдвигаемого зрачка, сетка 5×5, билинейная интерполяция по координате источника. `cat_eye_test.cpp` сверяет угловую, центральную и промежуточную PSF с эталоном NumPy (допуск 1e-7) и проверяет единичную сумму весов до обрезки границей кадра (допуск 1e-6). `tools/build.ps1`: 3/3 CTest пройдены.
- [x] **P3-5: `core/camera/` — RND-005.** Модель камеры и тонкой линзы, знаковый радиус CoC, единицы глубины, `+inf`/NaN/clipping. Критерий приёмки: паритет по CoC при конечном и бесконечном фокусном расстоянии.
- [x] **P3-6: `core/bokeh/` — RND-006.** Боке по карте глубины, слои `near`/`far`, Z-окклюзия с `depth_tolerance_m`, энергетический композитинг. Критерий приёмки: паритет по слоям и по итоговому кадру.
- [x] **P3-7: `core/flare/` — RND-008 и RND-009.** Геометрические отражения, включая off-screen источник, и дифракционные лучи со стриками. Паритет по положению и интенсивности проверен против NumPy на выбранных пикселях с отрицательным HDR; 28/28 GoogleTest и 3/3 CTest пройдены.
- [x] **P3-8: `core/lens/` — RND-010 и RND-011.** Дисторсия Brown–Conrady, анаморфизм, STMap, оба порядка рендера, хроматические аберрации. Обратное отображение и разница каналов сверены с NumPy с допуском `2e-6`; `tools/build.ps1`: 31/31 GoogleTest и 3/3 CTest пройдены.
- [x] **P3-9: `core/lens/` — RND-012.** `FitGhostProfile` подбирает отражения; `FitBokehProfile` подбирает радиус, cat-eye и общее усиление, `RenderFixedBokeh` применяет фиксированный профиль. Начальная сетка поиска боке 33×9 восстанавливает синтетические параметры при границах по умолчанию. C++ рендер совпадает с выбранными пикселями NumPy с допуском `2e-6`. Версионированный JSON версии 1 для обеих моделей совместим с файлами Python; проверены чтение этих файлов, сохранение/загрузка с повторным рендером и отказ при неизвестных полях. `tools/build.ps1`: 42/42 GoogleTest и 3/3 CTest пройдены.
- [ ] **P3-12: C++ OpenCL-бэкенд ядра.** OpenCL зафиксирован как основной GPU-backend MVP (решение №5 в `docs/OPEN_QUESTIONS.md`), но пункта на него в Phase 3 не было — риск всплыл бы в Phase 4. Перенос GPU-пути в C++: выбор платформы и устройства (на dev-машине их две — AMD iGPU и NVIDIA; Probe выбирает NVIDIA первой), контекст, буферы, перенос CPU↔GPU. На GPU обязательны только блики, боке, дифракция, дисторсия и хроматика; остальное остаётся на CPU. Модуль выносится в отдельную цель `core/gpu/`: guard `core_host_independence` должен остаться зелёным, а отсутствие OpenCL на машине не должно ломать сборку (цель опциональна), заголовки OpenCL — через FetchContent. Пункт вставлен перед P3-10, чтобы GPU-бэкенд был готов до слоя `render/` (память, кэш, тайлы). Критерий приёмки: паритет CPU↔OpenCL на эталонных сценариях `rnd/RND-001-highlight-extraction/` (подход `validate_parity.py`) плюс замер накладных расходов CPU↔GPU.
- [ ] **P3-10: `render/`.** Memory Manager, Render Cache с dirty flags, Tile Processing, ROI/RoD, Thread Safety, Abort — вместе с RND-014 (тайлы, потоковый ввод, кэш PSF). Критерий приёмки: результат тайлов совпадает с полнокадровым, отмена не оставляет частичного кадра.
- [ ] **P3-11: визуальная регрессия C++.** Сверка кадров ядра с референсами из `rnd/RND-001-highlight-extraction/`. Критерий приёмки: эталонный набор проходит на фиксированных сценах.

---

## PHASE 4 — OFX Plugin & MVP Release (`plugins/ofx/`, `plugins/nuke/`)
- [ ] Реализовать полноценный OFX-узел и маппинг параметров MVP (раздел 13 спецификации).
- [ ] Провести ручную установку и приёмку в NukeX 17.1v2 (контрольная сцена, Preview/Final, VRAM, стабильность).

---

## PHASE 5–8 — Post-MVP
- [ ] **Phase 5:** Advanced Optical System (Atmosphere/Halation, Lens Breathing, Physical Filters).
- [ ] **Phase 6:** Performance Tuning (Adaptive Quality: Interactive/Preview/Final, бенчмарки 1080p / 4K — 8K-кадр не помещается в 4 ГБ VRAM).
- [ ] **Phase 7:** Designer & UX (Flare/Bokeh Designer, Viewer Overlays, Preset Browser, A/B Comparison, AI Flare Assistant).
- [ ] **Phase 8:** Production Validation (Windows / Linux / macOS, полная визуальная регрессия).

### P3-12 progress (2026-12-17)

GPU Z-occlusion is now optional in `OpenClBackend::RenderDepthBokeh(..., depth, camera)`. The depth kernel rejects far samples behind a nearer destination using the CPU composite's focal-Z and tolerance rules. A real-GPU test compared the reconstructed composite with C++ `RenderDepthComposite` at zero and wide tolerances, including near/far and signed HDR; exact Z upload was checked (1 passed, 0 skipped). OpenCL-enabled build and 4/4 CTest passed. Next P3-12 slice: chain GPU Z → CoC → occluded layers → final composite with only final RGB downloaded; then diffraction, distortion, and transfer timings. Keep P3-12 open.

GPU CoC is available as `OpenClBackend::CircleOfConfusion(depth, camera, stats)`. It validates the camera through `Defocus`, preserves the signed near/far radius, handles invalid depth and infinite focus, and counts one Z upload and one CoC download. A real-GPU test compared finite/infinite focus, clipping, focal-plane, `+inf` and NaN depths against C++ `Defocus::RadiusMap` (1 passed, 0 skipped); OpenCL build and 4/4 CTest passed. This standalone diagnostic API still downloads CoC; the next P3-12 slice should connect Z → CoC → occluded depth composite entirely on GPU, with only final RGB downloaded. Keep P3-12 open.

GPU depth-bokeh layers now run in `OpenClBackend::RenderDepthBokeh` for a supplied signed CoC map. The CPU builds normalized PSF banks for integer radii, while highlight extraction, fractional-radius/field interpolation, and near/far accumulation stay on the GPU. A real-GPU test compared both layers with `RenderDepthBokeh` on signed-HDR, near/far, fractional-radius, edge, NaN-CoC and zero-radius cases; exact RGB+CoC+PSF-bank upload and two RGB-layer downloads were checked (1 passed, 0 skipped). OpenCL-enabled build and 4/4 CTest passed. Remaining P3-12 work: GPU CoC and Z-occluded depth composite, diffraction, distortion, and measured transfer costs. Keep P3-12 open.

Optional core/gpu target provides runtime OpenCL loading, NVIDIA preference, context/queue/buffers, a highlight kernel, and CPU-GPU transfer counters. OpenCL-Headers v2024.10.24 was downloaded to the ignored build directory (SHA-256 D6A6462588B913CBCD91E4DDC5CD85C53DCF59099E9A2962624FCF345896EA9B); the build script accepts -OpenCLHeadersPath for local source after Git FetchContent failed with SEC_E_NO_CREDENTIALS. OpenCL-enabled build: 4/4 CTest passed, including real GPU highlight parity and transfer-byte checks (1 passed, 0 skipped). Backend dispatch is serialized and device-name lookup releases resources on failure. Remaining P3-12 work: port bokeh/diffraction/distortion/chromatic kernels and benchmark transfer costs. Leave P3-12 open.

Fixed geometric bokeh now runs in `OpenClBackend::RenderBokeh`: CPU rasterizes the normalized PSF, while highlight extraction and convolution stay on the GPU. The 7×5 edge/HDR/signed-RGB parity test passed on a real OpenCL GPU (1 passed, 0 skipped); uploads are one RGB frame plus PSF and the sole download is the output RGB frame. OpenCL-enabled build: 4/4 CTest passed. Remaining P3-12 work: cat-eye/depth bokeh, diffraction, distortion, chromatic aberration, and measured transfer costs. Keep P3-12 open.

Chromatic aberration now runs in `OpenClBackend::ApplyChromatic`: CPU rasterizes three normalized PSFs; GPU convolution and inverse per-channel scale use two kernels with no intermediate download. A 7×5 edge/signed-HDR/off-center test passed against the C++ CPU reference on a real OpenCL GPU (1 passed, 0 skipped), including exact transfer-byte accounting. OpenCL-enabled build: 4/4 CTest passed. Remaining P3-12 work: cat-eye/depth bokeh, diffraction, distortion, and measured transfer costs. Keep P3-12 open.

Cat-eye bokeh now runs in `OpenClBackend::RenderBokeh(..., stats, cat_eye)`: the CPU builds a normalized 5×5 PSF bank, and the GPU interpolates weights by source position without downloading highlights. Real-GPU parity against `RenderFixedBokeh` passed for 9×7 and 1×7 edge/center/signed-HDR frames (1 passed, 0 skipped); exact RGB plus PSF-bank upload and sole RGB download were checked. OpenCL-enabled build: 4/4 CTest passed, including `core_host_independence`. Remaining P3-12 work: depth bokeh, diffraction, distortion, and measured transfer costs. Keep P3-12 open.

Depth-bokeh preparation: `RenderDepthComposite` now preserves the source exactly when the maximum aperture radius is zero; previously it subtracted highlights although `Splat` emitted no layer. The new signed-HDR regression and all 4 focused depth tests passed; OpenCL-enabled build, 4/4 CTest and 4/4 GPU tests passed (0 skipped). GPU near/far layers, CoC, Z-occlusion, diffraction, distortion and measured transfer costs remain open under P3-12.
