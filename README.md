# OpticalFX

Первый рабочий прототип оптического ядра — [RND-001: HDR Highlight Extraction](rnd/RND-001-highlight-extraction/README.md). Он выполняется вне NukeX.

## Спецификации v1.1

- [Technical Design Specification](docs/OpticalFX_Technical_Design_Specification_v1.1.pdf)
- [Optical R&D Specification](docs/OpticalFX_Optical_RnD_Specification_v1.1.pdf)

### Дополнение к спецификациям v1.1 · ACES

Все целевые проекты NukeX работают в ACES через OCIO. Внутреннее пространство оптических вычислений и эталонных сцен OpticalFX — линейный ACEScg (AP1). Интеграция должна пользоваться активной конфигурацией OCIO проекта, учитывать фактическое рабочее пространство на входе и возвращать результат в пространство, ожидаемое хостом. Входы ACES2065-1 (AP0) и ACEScct требуют преобразования в ACEScg перед вычислениями. Преобразование для Viewer применяется после оптических вычислений. [Спецификация ACEScg](https://docs.acescentral.com/encodings/acescg/)

## Работа на двух машинах

После создания пустого удалённого репозитория один раз подключите его и отправьте историю с первой машины:

```sh
git remote add origin <адрес-репозитория>
git push -u origin main
```

На второй машине клонируйте репозиторий:

```sh
git clone <адрес-репозитория> OpticalFX
cd OpticalFX
```

Перед началом работы на любой машине выполните `git pull --ff-only`. Перед переходом на другую машину проверьте `git status`, закоммитьте изменения и выполните `git push`. На другой машине снова выполните `git pull --ff-only`. Незакоммиченные правки остаются в рабочей копии той машины, где их внесли.
