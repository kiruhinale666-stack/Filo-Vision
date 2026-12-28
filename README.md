# Filo Vision

Видеорегистратор из телефона с распознаванием объектов прямо на устройстве.
Без интернета, аккаунтов, рекламы и трекинга.

[English version below](#english)

## Что умеет

- Запись видео с задней камеры в портретном режиме, циклически сегментами
  по 3 минуты; хранятся последние 10 сегментов, старые удаляются сами.
- Видео сохраняется в галерею телефона: `Movies/FiloVision`.
- Нейросеть SSD MobileNet COCO (TensorFlow Lite) работает офлайн на телефоне
  и обводит рамками людей, машины, велосипеды, мотоциклы, автобусы,
  грузовики, поезда, светофоры и знаки STOP.
- Предупреждение «БЛИЗКО!» с вибрацией и звуком, когда человек или транспорт
  близко и по центру кадра. Такие сегменты помечаются `_ALARM` и не
  удаляются при циклической чистке.
- Кнопка «Фото»: снимок в `Pictures/FiloVision`.
- Кнопка «Записи»: список видео и фото прямо в приложении, просмотр и
  удаление без галереи.
- Звук не пишется. Разрешения: только камера (`CAMERA`) и вибрация
  (`VIBRATE`). Сеть не используется, данные никуда не отправляются.

Честно: это помощник-глаза, а не автопилот и не гарантия безопасности.
Одна камера телефона — не Tesla Vision: возможны пропуски и ложные
срабатывания, а близость оценивается грубо, по размеру рамки, а не
дальномером. Телефон при записи и распознавании греется и расходует батарею.

## Сборка

Требования: JDK 17, Android SDK platform 34, Gradle 8.7
(или сгенерируйте wrapper: `gradle wrapper --gradle-version 8.7`).

```sh
gradle :app:assembleRelease
```

Модель SSD MobileNet COCO не лежит в репозитории бинарём: при сборке она
скачивается с официального хранилища TensorFlow и проверяется по SHA-256,
см. `NOTICE.md`. Неподписанный release APK появится в
`app/build/outputs/apk/release/`.

## Лицензия

Filo Vision распространяется по лицензии **GPL-3.0-or-later**, см. `LICENSE`.
TensorFlow Lite и модель SSD MobileNet COCO — Apache-2.0, см. `NOTICE.md`.

Автор: [kiruhinale666-stack](https://github.com/kiruhinale666-stack)

---

<a id="english"></a>

# Filo Vision (English)

A phone dashcam with on-device object detection. No network, accounts,
ads, analytics, or tracking.

## Features

- Portrait video recording from the rear camera in 3-minute loop segments;
  the last 10 segments are kept, older ones are deleted automatically.
- Videos are saved to the phone gallery: `Movies/FiloVision`.
- An SSD MobileNet COCO neural network (TensorFlow Lite) runs offline on
  the phone and draws boxes around people, cars, bicycles, motorcycles,
  buses, trucks, trains, traffic lights, and stop signs.
- A "CLOSE!" warning with vibration and sound when a person or vehicle is
  close and centered. Such segments are marked `_ALARM` and are never
  deleted by the loop cleanup.
- Photo button: saves a snapshot to `Pictures/FiloVision`.
- Recordings button: list, play, view, and delete videos and photos inside
  the app.
- No audio is recorded. Permissions: `CAMERA` and `VIBRATE` only.
  The network is never used and no data leaves the phone.

Honestly: this is a helper, not autopilot and not a safety guarantee.
One phone camera is not Tesla Vision — detections can be missed or false,
and closeness is estimated roughly from box size, not measured by a range
finder. Recording plus detection heats the phone and drains the battery.

## Build

Requirements: JDK 17, Android SDK platform 34, Gradle 8.7
(or generate the wrapper with `gradle wrapper --gradle-version 8.7`).

```sh
gradle :app:assembleRelease
```

The SSD MobileNet COCO model is not committed as a binary: the build
downloads it from the official TensorFlow storage URL and verifies its
SHA-256; see `NOTICE.md`. The unsigned release APK is produced under
`app/build/outputs/apk/release/`.

## License

Filo Vision is licensed under **GPL-3.0-or-later**, see `LICENSE`.
TensorFlow Lite and the SSD MobileNet COCO model are Apache-2.0,
see `NOTICE.md`.

Author: [kiruhinale666-stack](https://github.com/kiruhinale666-stack)
