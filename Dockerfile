FROM mcr.microsoft.com/playwright/python:v1.49.1-noble

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sentinel_runner ./sentinel_runner

ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "sentinel_runner"]
