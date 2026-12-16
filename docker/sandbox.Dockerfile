# Sandbox for agent runs. No network at run time, non-root agent user, pytest baked in.
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTEST_ADDOPTS="-p no:cacheprovider"

RUN pip install --no-cache-dir pytest==8.3.4 \
    && useradd --create-home --uid 1000 agent \
    && mkdir -p /work /grader \
    && chown agent:agent /work

WORKDIR /work
CMD ["sleep", "infinity"]
