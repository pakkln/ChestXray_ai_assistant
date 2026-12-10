
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    GRADIO_SERVER_NAME=0.0.0.0

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/

COPY experiments/threshold_tuning/thresholds.json \
     ./experiments/threshold_tuning/thresholds.json

RUN useradd --create-home appuser

USER appuser

EXPOSE 7860 8000

CMD ["python", "-m", "app.demo"]
