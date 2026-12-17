# OpticalFX Probe: ручная установка на Kubuntu

Целевой хост: NukeX 17.1v2, Linux x86-64. Это диагностический Probe Phase 2, а не готовый эффект. Совместимость с NukeX на Kubuntu подтверждается только запуском в хосте.

## Сборка

В корне репозитория запустите `bash tools/build-linux.sh`. Нужны CMake 3.20+, GCC с C++17, Make, `file` и `nm`; для полных тестов ядра нужен GoogleTest (CMake сначала ищет системный GTest, затем получает закреплённый v1.17.0 через FetchContent). Скрипт собирает Release в `build/linux-release`, запускает CTest, проверяет ELF, экспорт OFX-функций и динамические зависимости, затем создаёт `build/OpticalFXProbe-manual-install-kubuntu.tar.gz`.

На Windows с работающим Docker Desktop и Linux/WSL 2 backend можно запустить `powershell -File tools\build-kubuntu-docker.ps1`. Контейнер Ubuntu 24.04 использует тот же скрипт и сохраняет архив в `build/` проекта.

Для диагностики OpenCL в NukeX нужен установленный Linux OpenCL loader `libOpenCL.so.1` и драйвер GPU с OpenCL runtime. Сам Probe загружается и без OpenCL; в `probeReport` тогда будет указана причина отсутствия GPU. Другие зависимости бинарника проверьте командой `ldd OpticalFXProbe.ofx` на машине NukeX. При переносе архива на другую версию Kubuntu совместимость glibc и libstdc++ проверяется на целевой машине.

## Установка и проверка

1. Закройте NukeX. Распакуйте архив в `~/.local/share/OpticalFX/OFX/`. В итоге файл должен находиться по пути `~/.local/share/OpticalFX/OFX/OpticalFXProbe.ofx.bundle/Contents/Linux-x86-64/OpticalFXProbe.ofx`.
2. Запустите NukeX из терминала с `export OFX_PLUGIN_PATH="$HOME/.local/share/OpticalFX/OFX${OFX_PLUGIN_PATH:+:$OFX_PLUGIN_PATH}"`. Затем вызовите установленный NukeX 17.1v2 обычной командой запуска. Если bundle не найден, проверьте переменную в том же терминале и перезапустите NukeX.
3. Соберите контрольную цепочку `Constant → OpticalFX Probe → Viewer` с RGBA float. Probe должен передавать изображение без изменения. Для проверки signed HDR используйте float EXR с отрицательными значениями и значениями больше 1, сравните вход и выход через `Merge (difference)`.
4. Выделите подключённый Probe и запустите в Nuke Script Editor: `exec(open('/полный/путь/к/host_smoke_test.py', encoding='utf-8').read())`. Скрипт проверяет параметры камеры, `probeReport` и 12 RGBA-сэмплов. Сохраните текст отчёта. Для P2-3 отдельно проверьте имя GPU, создание буфера и время передач CPU↔GPU. Для P2-4 нужен реальный Nuke Camera Adapter; этот Probe проверяет только канал ручной передачи параметров.

Обновление: закройте NukeX, сохраните старый bundle и замените его новым целиком. Откат: закройте NukeX, верните сохранённый bundle либо удалите его каталог и запись из `OFX_PLUGIN_PATH`.
