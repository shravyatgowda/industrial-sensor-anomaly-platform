FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir "psycopg[binary]>=3.2"
COPY src ./src
COPY data/processed ./data/processed
COPY models ./models
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "sensor_anomaly.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
