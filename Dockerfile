FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY models ./models
EXPOSE 8000
CMD ["uvicorn", "greengrader.app:app", "--host", "0.0.0.0", "--port", "8000"]
