FROM python:3.12-slim

# Install build dependencies
RUN apt-get update && apt-get install -y \
    && rm -rf /var/lib/apt/lists/*

# Install uv.
COPY --from=ghcr.io/astral-sh/uv:0.7.21 /uv /uvx /bin/

WORKDIR /app

COPY uv.lock pyproject.toml README.md ./

RUN uv sync --frozen --no-cache && uv remove torchvision wandb ipykernel opencv-python scipy torch && uv pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY app/* .

WORKDIR /app

CMD ["uv", "run", "uvicorn", "main:app", "--port", "8000", "--host", "0.0.0.0"]