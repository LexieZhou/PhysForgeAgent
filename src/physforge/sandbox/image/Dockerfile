# PhysForge sandbox image (Docker backend). The E2B template is built from the same
# requirements.txt by `physforge sandbox build --backend e2b`.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt

RUN useradd --create-home --uid 1000 sandbox \
    && mkdir -p /work && chown sandbox:sandbox /work

USER sandbox
WORKDIR /work
CMD ["sleep", "infinity"]
