FROM python:3.12-slim-bookworm
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libegl1 libx11-6 libxi6 libxrandr2 libxcursor1 libxinerama1 libsm6 libice6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . /app
RUN python -m pip install --no-cache-dir torch==2.10.0 --index-url ${TORCH_INDEX_URL} \
    && python -m pip install --no-cache-dir --extra-index-url https://archive.panda3d.org/simple/ \
       -c constraints-physics.txt '.[dev]'
ENTRYPOINT ["python", "-m", "snooker_ai.train"]
CMD ["--device", "cuda", "--out", "/runs/selfplay"]
