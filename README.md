# kyrgyz-tts

Кыргызский синтез речи для сайта оповещения Intellect Pro School.
Модель — [AkylAI tts-mini](https://github.com/Akyl-AI/tts-mini) (Matcha-TTS + HiFi-GAN, MIT), CPU.

## API
- `GET /health`
- `POST /synthesize` — `{"text": "Бакиров Айбек, фойеге келсин.", "rate": 1.0}`, заголовок `X-Api-Key: $TTS_SECRET` → `audio/mpeg`

## Запуск
```
docker build -t kyrgyz-tts . && docker run -p 7860:7860 -e TTS_SECRET=... kyrgyz-tts
```
Разворачивается как Docker Space на Hugging Face (порт 7860). Секрет `TTS_SECRET` задаётся в настройках Space.

Код Matcha-TTS вендорен из Akyl-AI/tts-mini (MIT, см. `LICENSE-matcha-akylai`).
