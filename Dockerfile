FROM python:3.11-slim
WORKDIR /workspace
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml /workspace/
COPY src /workspace/src
RUN pip install --no-cache-dir .
RUN useradd -m -u 10001 robotops && mkdir -p /workspace/state /workspace/artifacts && chown -R robotops:robotops /workspace/state /workspace/artifacts
USER robotops
CMD ["uvicorn", "robotics_ai_ops.asgi:app", "--host", "0.0.0.0", "--port", "8000"]
