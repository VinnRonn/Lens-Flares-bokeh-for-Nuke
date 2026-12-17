# OpticalFX Probe (Phase 2)

Минимальный OFX Filter для проверки обнаружения узла в NukeX 17.1v2. Узел `OpticalFX Probe` копирует 32-bit float RGBA пиксели без изменения, включая отрицательные значения и HDR > 1.

Дополнительно Probe снимает диагностику, которая нужна для закрытия Phase 2:

- **доступный GPU API** — загрузка `OpenCL.dll`, перечисление платформ и устройств, имя устройства, версия драйвера, объём VRAM, проверка создания контекста и буфера;
- **накладные расходы CPU↔GPU** — замер времени записи и чтения буфера размером с кадр и расчёт пропускной способности;
- **канал параметров** — значения `cameraFov`, `cameraFocusDistance` и `cameraSource`, которые в Phase 4 будут заполняться адаптером 3D-камеры NukeX.

Результаты пишутся в строковый параметр `probeReport` — их видно прямо в узле — и дублируются в лог NukeX.

## Сборка на Windows

Нужны CMake 3.20+, Visual Studio с MSVC C++ и Windows SDK. Заголовки OpenFX SDK 1.5.1 уже лежат в `third_party/openfx/include`.

### Короткий путь (рекомендуется)

```powershell
powershell -File tools\build.ps1
```

Скрипт сам находит Visual Studio, поднимает окружение MSVC x64 и собирает пресет `ninja-release` в `build/ninja-release`. Каталог намеренно отличается от `build/vs`, который использует CMake Tools в VS Code: две сборки не делят один кэш CMake. `cmake` в PATH не требуется — нужна только Visual Studio с MSVC.

### Через пресеты вручную

Из корня проекта:

```powershell
cmake --preset vs
cmake --build --preset vs-release
```

Результат: `build/vs/OpticalFXProbe.ofx.bundle/Contents/Win64/OpticalFXProbe.ofx`.

Пресет `vs` настроен на генератор `Visual Studio 18 2026`. Если установлен Visual Studio 2022, замените генератор в `CMakePresets.json` на `Visual Studio 17 2022`: имя генератора должно соответствовать установленной версии Visual Studio, иначе конфигурация падает на шаге `project`.

### Вручную

```powershell
cmake -S . -B build/ofx-probe -G "Visual Studio 18 2026" -A x64
cmake --build build/ofx-probe --config Release --target OpticalFXProbe
```

`cmake` не входит в PATH по умолчанию. Используйте копию из Visual Studio (`Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe`) или добавьте её в PATH.

Альтернатива — Ninja из Visual Studio. Запустите `Developer PowerShell for VS`, затем:

```powershell
cmake --preset ninja-release
cmake --build --preset ninja-release
```

### Проверка сборки

```powershell
ctest --preset vs-release --output-on-failure
```

Тест `opticalfx_probe_exports` проверяет, что модуль экспортирует `OfxGetNumberOfPlugins` и `OfxGetPlugin`. Без этих точек входа хост не загрузит узел, и проверка в NukeX закончится ничем.

### Runtime

Плагин собирается со статической CRT (`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`), поэтому **Visual C++ Redistributable на машине хоста не требуется** и дополнительные DLL проект не поставляет. Соберите с `-DOPTICALFX_STATIC_CRT=OFF`, если нужна общая CRT.

## Ручная установка и проверка в NukeX 17.1v2

1. Закройте NukeX. Скопируйте **весь** `OpticalFXProbe.ofx.bundle` в отдельную папку, например `%LOCALAPPDATA%/OpticalFX/OFX/OpticalFXProbe.ofx.bundle`.
2. Установите `OFX_PLUGIN_PATH` на **родительскую папку** bundle (`%LOCALAPPDATA%/OpticalFX/OFX`). В PowerShell для запуска из того же окна:

   ```powershell
   $env:OFX_PLUGIN_PATH = "$env:LOCALAPPDATA\OpticalFX\OFX"
   & '<полный путь к исполняемому файлу NukeX 17.1v2>'
   ```

   Подставьте фактический путь вашей установленной версии NukeX 17.1v2 и нужные ей аргументы запуска. Если `OFX_PLUGIN_PATH` уже содержит другие каталоги, добавьте папку через `;`, не удаляя существующие записи.
3. Создайте `Constant` с RGBA float, подключите `OpticalFX Probe` (поиск узла по имени), затем `Viewer`. Ожидается изображение без изменения. Для более строгой проверки используйте float EXR с отрицательными и HDR значениями и сравните выход с входом через `Merge (difference)`.
4. Раскройте параметр `probeReport` в узле. Он должен содержать версию OFX API хоста, состояние OpenCL (устройство, драйвер, VRAM), замер скорости CPU↔GPU и прочитанные значения параметров камеры. Скопируйте содержимое в отчёт о приёмке.
5. Если узел не появился, проверьте, что bundle содержит `Contents/Win64/OpticalFXProbe.ofx`, переменная видна процессу NukeX, а установленный NukeX 64-разрядный. Перезапустите NukeX после изменений.

### Автоматическая часть проверки в хосте

Подключите к Probe `Constant` либо float EXR с отрицательными и HDR значениями, выделите узел Probe и выполните в Script Editor:

```python
exec(open(r"C:\путь\к\host_smoke_test.py", encoding="utf-8").read())
```

Скрипт проверяет наличие четырёх параметров, задаёт контрольные значения камеры, сравнивает 12 RGBA-сэмплов входа и выхода с относительным допуском `1e-5` и требует отчёт `probeReport` с диагностикой OFX, GPU и переданными значениями. `PASS` подтверждает только эти проверки. Для P2-3 сохраните текст отчёта, проверьте в нём конкретное устройство OpenCL и результат CPU↔GPU измерения; для этого на хосте нужен драйвер GPU с OpenCL runtime. Отсутствие GPU либо ошибка буфера означают, что этот пункт не пройден. Для P2-4 ручная установка параметров проверяет канал OFX, но получение данных от настоящей 3D-камеры требует отдельного Nuke adapter, которого пока нет.

Обновлённый скрипт печатает `OpticalFX Probe START` с версией Nuke перед проверками и `PASS` либо `FAIL` в конце. Если виден только текст `probeReport`, запустите файл `host_smoke_test.py` из нового архива и сохраните весь вывод Script Editor.

Проверка на Kubuntu 24.04 в NukeX 17.1v2: `OpticalFX Probe PASS`, 12 RGBA-сэмплов, максимальная ошибка 0.0. OpenCL: NVIDIA GeForce RTX 2080 Ti, драйвер 580.196.07; буфер 6.3 MB, запись 0.902 ms, чтение 0.869 ms, полный обмен 7.49 GB/s. Эти времена относятся к одному замеру Probe, а не к времени рендера полного кадра. Поле `host OFX API` показало `0` и пока не годится для определения версии API хоста.

Обновление: закройте NukeX, замените весь bundle новым из Release-сборки, запустите NukeX снова. Откат: закройте NukeX и верните сохранённую копию bundle либо удалите папку bundle и запись из `OFX_PLUGIN_PATH`.

Проверка загрузки в NukeX и контрольной сцены остаётся ручным этапом Phase 2; наличие DLL само по себе её не подтверждает.

## Сборка на Kubuntu

На Kubuntu x86-64 запустите `bash tools/build-linux.sh` из корня репозитория. Скрипт собирает ELF bundle, запускает CTest и создаёт `build/OpticalFXProbe-manual-install-kubuntu.tar.gz`. Требования, ручная установка в NukeX 17.1v2 и откат описаны в [INSTALL-KUBUNTU.md](INSTALL-KUBUNTU.md). Linux-сборка должна выполняться в Linux-среде; Windows bundle для неё не подходит.

Для сборки на Windows через Docker Desktop с Linux/WSL 2 backend используйте `powershell -File tools\build-kubuntu-docker.ps1`. Он запускает тот же Linux-скрипт в контейнере Ubuntu 24.04. Выходной архив появится в `build/` на Windows.
