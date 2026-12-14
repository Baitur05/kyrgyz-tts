"""HTTP-обёртка над engine.py (если когда-нибудь появится хостинг с CPU).

POST /synthesize  {"text": "...", "rate": 1.0}  header X-Api-Key  ->  audio/mpeg
GET  /health
"""
import os, hmac, time, typing
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from engine import synth_mp3

SECRET = os.environ.get("TTS_SECRET", "")
app = FastAPI(title="kyrgyz-tts", docs_url=None, redoc_url=None)


class Req(BaseModel):
    text: str = Field(min_length=1, max_length=300)
    rate: float = Field(default=1.0, ge=0.6, le=1.6)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/synthesize")
def synthesize(req: Req, x_api_key: typing.Optional[str] = Header(default=None)):
    if not SECRET:
        raise HTTPException(503, "TTS_SECRET is not set")
    if not x_api_key or not hmac.compare_digest(x_api_key, SECRET):
        raise HTTPException(401, "unauthorized")
    t0 = time.time()
    try:
        mp3 = synth_mp3(req.text, req.rate)
    except ValueError:
        raise HTTPException(400, "empty text")
    return Response(mp3, media_type="audio/mpeg",
                    headers={"X-Synth-Seconds": f"{time.time() - t0:.2f}", "X-Voice": "AkylAI (ky)"})
