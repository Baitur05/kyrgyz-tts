# kyrgyz-tts

Кыргызский синтез речи для сайта оповещения Intellect Pro School.
Модель — [AkylAI tts-mini](https://github.com/Akyl-AI/tts-mini) (Matcha-TTS + HiFi-GAN, MIT), CPU.

## API
- `GET /health`
- `POST /synthesize` — `{"text": "Бакиров Айбек, фойеге келсин.", "rate": 1.0}`, заголовок `X-Api-Key: $TTS_SECRET` → `audio/mpeg`

## Пакетная озвучка (основной режим, без сервера)
`.github/workflows/synth.yml` раз в час (и по кнопке **Run workflow**) запускает `worker.py`:
1. `GET  $SITE_URL/api/ky-jobs` → фразы без аудио (имя × место + хвосты фраз + промахи кэша);
2. синтез на CPU раннера GitHub Actions;
3. `POST $SITE_URL/api/ky-jobs` → mp3 в кэш сайта (Upstash Redis).

Нужен секрет репозитория `KY_WORKER_KEY` (тот же, что в Vercel). Если работы нет, тяжёлые шаги пропускаются.

## Запуск как HTTP-сервиса (если появится хостинг с CPU)
```
docker build -t kyrgyz-tts . && docker run -p 7860:7860 -e TTS_SECRET=... kyrgyz-tts
```
Разворачивается как Docker Space на Hugging Face (порт 7860). Секрет `TTS_SECRET` задаётся в настройках Space.

Код Matcha-TTS вендорен из Akyl-AI/tts-mini (MIT, см. `LICENSE-matcha-akylai`).
