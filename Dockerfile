# Python environment for CPU-based model deployment
FROM python:3.12.10-slim

# Configure Python execution
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Limit numerical library thread usage
ENV OMP_NUM_THREADS=2
ENV OPENBLAS_NUM_THREADS=2
ENV MKL_NUM_THREADS=2

WORKDIR /app

# Install system dependencies required by XGBoost
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install only deployment dependencies
COPY requirements-docker.txt .

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-docker.txt

# Copy the application and required model artifacts
COPY . .

# Prepare persistent runtime storage
RUN mkdir -p /app/runtime

# Application service ports
EXPOSE 5000 8000 8501