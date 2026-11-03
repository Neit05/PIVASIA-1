# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1

WORKDIR /app

# Cài dependencies trước để tận dụng Docker layer cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY agent ./agent
# Cấu hình (.env) truyền lúc chạy qua env_file của compose — không đưa vào image.

# Thư mục output ghi ra file JSON kết quả
RUN mkdir -p /app/output
ENV OUTPUT_DIR=/app/output

EXPOSE 8080

# Healthcheck đơn giản dựa trên endpoint /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')" || exit 1

CMD ["uvicorn", "agent.web:app", "--host", "0.0.0.0", "--port", "8080"]
