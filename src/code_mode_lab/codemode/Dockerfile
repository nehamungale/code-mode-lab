# The sandbox image: Python and runner.py, nothing else. No lab code, no oracle, no keys.
# Build: docker build -t code-mode-lab-sandbox src/code_mode_lab/codemode
# Limits (network, memory, read-only root) are set at `docker run` time in sandbox.py.
FROM python:3.12-slim

RUN useradd --create-home --uid 10001 sandbox
COPY runner.py /sandbox/runner.py

USER 10001
WORKDIR /tmp
ENV PYTHONDONTWRITEBYTECODE=1
# -I: isolated mode (ignores PYTHON* env vars and the current dir); -u: unbuffered.
ENTRYPOINT ["python", "-I", "-u", "/sandbox/runner.py"]
