FROM python:3.11-slim-bookworm
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    slurm-wlm munge libmunge2 && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
COPY pyproject.toml /workspace/
COPY src /workspace/src
RUN python -m pip install --no-cache-dir .
RUN useradd -m -u 10001 robotops
COPY slurm/start.sh /usr/local/bin/start-robotops-slurm
RUN chmod 755 /usr/local/bin/start-robotops-slurm
ENTRYPOINT ["/usr/local/bin/start-robotops-slurm"]
