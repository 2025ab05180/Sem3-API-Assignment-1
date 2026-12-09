FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pipeline/ pipeline/
COPY app/ app/
COPY api_access/ api_access/
COPY data/raw/ data/raw/
COPY outputs/ outputs/
COPY models/ models/

EXPOSE 8000

# Default: REST API + dashboard. docker-compose.yml also starts the scheduled
# pipeline from the same image with `python -m pipeline.deploy`.
# PREFECT_API_URL / PREFECT_API_KEY are passed in at run time.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
