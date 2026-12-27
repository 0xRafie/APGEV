# APGEV web demo. Build from the repository root, with apgev_final.pt (v1.0.0 release) in the root:
#   docker build -f demo/Dockerfile -t apgev-demo .
#   docker run -p 8000:8000 apgev-demo
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HOST=0.0.0.0 PORT=8000
WORKDIR /srv
COPY requirements.txt .
COPY demo/requirements.txt demo/
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r demo/requirements.txt
COPY apgev apgev
COPY configs configs
COPY demo demo
COPY apgev_final.pt .
RUN useradd -m app && chown -R app /srv
USER app
EXPOSE 8000
CMD ["python", "demo/backend/app.py"]
