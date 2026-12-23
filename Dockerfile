FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

COPY pyproject.toml ./
RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn>=0.32.0" \
    "pypdf>=5.0.0" \
    "python-multipart>=0.0.12" \
    "httpx>=0.28.0" \
    "pydantic>=2.9.0" \
    "fpdf2>=2.8.0"

COPY app ./app
COPY static ./static
COPY eval ./eval
COPY README.md ./

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
