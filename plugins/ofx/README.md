# OpticalFX Probe (Phase 2)

Минимальный OFX Filter для проверки обнаружения узла в NukeX 16. Узел `OpticalFX Probe` копирует 32-bit float RGBA пиксели без изменения, включая отрицательные значения и HDR > 1. GPU и оптические эффекты в эту проверку не входят.

## Сборка на Windows

Нужны CMake 3.20+, Visual Studio 2022 с MSVC C++ и Windows SDK. Заголовки OpenFX SDK 1.5.1 уже лежат в `third_party/openfx/include`. Из корня проекта в PowerShell:

```powershell
cmake -S . -B build/ofx-probe -G "Visual Studio 17 2022" -A x64
cmake --build build/ofx-probe --config Release --target OpticalFXProbe
```

Результат: `build/ofx-probe/OpticalFXProbe.ofx.bundle/Contents/Win64/OpticalFXProbe.ofx`. Это CPU-only сборка; GPU драйвер не требуется. Для Release требуется совместимый Microsoft Visual C++ Redistributable 2015–2022, если runtime не установлен с Nuke или Visual Studio. Дополнительных DLL проект не поставляет.

## Ручная установка и проверка в NukeX 16

1. Закройте NukeX. Скопируйте **весь** `OpticalFXProbe.ofx.bundle` в отдельную папку, например `%LOCALAPPDATA%/OpticalFX/OFX/OpticalFXProbe.ofx.bundle`.
2. Установите `OFX_PLUGIN_PATH` на **родительскую папку** bundle (`%LOCALAPPDATA%/OpticalFX/OFX`). В PowerShell для запуска из того же окна:

   ```powershell
   $env:OFX_PLUGIN_PATH = "$env:LOCALAPPDATA\OpticalFX\OFX"
   & '<полный путь к исполняемому файлу NukeX 16>'
   ```

   Подставьте фактический путь вашей установленной версии NukeX 16 и нужные ей аргументы запуска. Если `OFX_PLUGIN_PATH` уже содержит другие каталоги, добавьте папку через `;`, не удаляя существующие записи.
3. Создайте `Constant` с RGBA float, подключите `OpticalFX Probe` (поиск узла по имени), затем `Viewer`. Ожидается изображение без изменения. Для более строгой проверки используйте float EXR с отрицательными и HDR значениями и сравните выход с входом через `Merge (difference)`.
4. Если узел не появился, проверьте, что bundle содержит `Contents/Win64/OpticalFXProbe.ofx`, переменная видна процессу NukeX, а установленный NukeX 64-разрядный. Перезапустите NukeX после изменений.

Обновление: закройте NukeX, замените весь bundle новым из Release-сборки, запустите NukeX снова. Откат: закройте NukeX и верните сохранённую копию bundle либо удалите папку bundle и запись из `OFX_PLUGIN_PATH`.

Проверка загрузки в NukeX и контрольной сцены остаётся ручным этапом Phase 2; наличие DLL само по себе её не подтверждает.
