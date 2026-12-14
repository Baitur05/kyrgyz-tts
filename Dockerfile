FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng ffmpeg curl build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Веса AkylAI tts-mini (MIT) из GitHub releases
RUN mkdir -p /models \
 && curl -fsSL -o /models/akyl_ai.ckpt https://github.com/Akyl-AI/tts-mini/releases/download/AkylAI-TTS/checkpoint_epoch.499.ckpt \
 && curl -fsSL -o /models/generator_v1 https://github.com/Akyl-AI/tts-mini/releases/download/AkylAI-TTS/generator_v1
COPY . .
RUN cd matcha/utils/monotonic_align && python -c "from setuptools import setup, Extension; from Cython.Build import cythonize; import numpy, sys; sys.argv=['x','build_ext','--inplace']; setup(ext_modules=cythonize([Extension('core',['core.pyx'],include_dirs=[numpy.get_include()])]))" \
 && rm -rf build
RUN useradd -m -u 1000 user && chown -R user /app
USER user
ENV MODEL_DIR=/models PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
