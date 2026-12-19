FROM python:3.12-slim AS dependencies

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

RUN python -m venv "${VIRTUAL_ENV}"
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements.txt

FROM python:3.12-slim AS runtime

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN groupadd --system --gid 10001 chronosmesh \
    && useradd --system --uid 10001 --gid chronosmesh \
        --home-dir /nonexistent --shell /usr/sbin/nologin chronosmesh

WORKDIR /app

COPY --from=dependencies /opt/venv /opt/venv
COPY --chown=chronosmesh:chronosmesh core/ /app/core/
COPY --chown=chronosmesh:chronosmesh intelligence/ /app/intelligence/
COPY --chown=chronosmesh:chronosmesh server/ /app/server/

USER chronosmesh

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)" || exit 1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
