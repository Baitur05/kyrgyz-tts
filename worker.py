"""Пакетная озвучка для сайта оповещения: берёт с сайта фразы без аудио, синтезирует, загружает.

Фразы приходят с сайта: имена, хвосты ru/en (английский — кириллицей) и полные кыргызские фразы.

env: SITE_URL (https://intellect-call.vercel.app), KY_WORKER_KEY, MODEL_DIR, TIME_BUDGET_SEC
"""
import base64, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

SITE = os.environ["SITE_URL"].rstrip("/")
KEY = os.environ["KY_WORKER_KEY"]
BUDGET = float(os.environ.get("TIME_BUDGET_SEC", "2400"))


def call(method, body=None):
    req = urllib.request.Request(f"{SITE}/api/ky-jobs", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"X-Worker-Key": KEY, "Content-Type": "application/json",
                                          "User-Agent": "kyrgyz-tts-worker"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main():
    jobs = call("GET")
    print(f"total={jobs['total']} pending={jobs['pending']}")
    if "--check" in sys.argv:  # быстрый шаг в CI: есть ли работа
        with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
            f.write(f"pending={jobs['pending']}\n")
        return
    if not jobs["items"]:
        return
    from engine import synth_mp3  # тяжёлый импорт только когда есть работа
    t0, ok, fail = time.time(), 0, 0
    pool = ThreadPoolExecutor(max_workers=4)  # загрузка идёт параллельно с синтезом
    uploads = []
    for it in jobs["items"]:
        if time.time() - t0 > BUDGET:
            print("time budget reached"); break
        name = it["n"].rstrip(". ")
        tail = it["t"]
        text = f"{name}, {tail[:1].lower()}{tail[1:]}" if name else tail
        rate = min(1.6, max(0.6, float(it["r"]) / 0.9))
        try:
            mp3 = synth_mp3(text, rate)
        except Exception as e:  # noqa: BLE001
            fail += 1; print(f"ERR {text}: {e}"); continue
        body = {"n": it["n"], "t": it["t"], "r": it["r"], "b64": base64.b64encode(mp3).decode()}
        uploads.append((text, pool.submit(call, "POST", body)))
    for text, fut in uploads:
        try:
            fut.result(); ok += 1; print(f"ok  {text}")
        except Exception as e:  # noqa: BLE001
            fail += 1; print(f"ERR upload {text}: {e}")
    pool.shutdown()
    print(f"done ok={ok} fail={fail} in {time.time() - t0:.0f}s")
    if fail and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
