FROM python:3.12.16-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/srv/vendor \
    ROUTE_HOME=/srv/work ROUTE_RELEASE=stable ROUTE_LOG=- \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements-api.txt ./
RUN python -m pip install --no-cache-dir --no-compile --target /srv/vendor -r requirements-api.txt
COPY app/ ./app/
COPY --chown=10001:10001 work/releases/ ./work/releases/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).close()"]
CMD ["python", "-m", "uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
