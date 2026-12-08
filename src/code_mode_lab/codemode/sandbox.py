"""Start a runner and talk to it over pipes.

docker()  the real sandbox: a fresh container per execution, no network, read-only root,
          capped memory/CPU/processes, no Linux capabilities, non-root user.
local()   TESTS ONLY. The runner as a plain subprocess: same machine, files, network and
          env as you. It exists so the protocol can be tested quickly without Docker.
"""

import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import IO

HERE = Path(__file__).parent
RUNNER = HERE / "runner.py"
IMAGE = "code-mode-lab-sandbox"


@dataclass(frozen=True)
class Limits:
    memory: str = "256m"
    cpus: float = 1.0
    pids: int = 64
    tmp_mb: int = 16


class Process:
    """A running runner with text pipes to it. kill() is idempotent and safe from any thread."""

    def __init__(self, argv: list[str], kill_argv: list[str] | None = None, name: str = ""):
        self.name = name
        # A file, not a pipe: nobody reads stderr while running, and a full pipe would block.
        self._stderr = tempfile.TemporaryFile()  # noqa: SIM115
        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._kill_argv = kill_argv
        self._lock = threading.Lock()
        self.killed = False

    @property
    def stdin(self) -> IO[str]:
        assert self._proc.stdin is not None  # always set: Popen was given stdin=PIPE
        return self._proc.stdin

    @property
    def stdout(self) -> IO[str]:
        assert self._proc.stdout is not None
        return self._proc.stdout

    @property
    def returncode(self) -> int | None:
        return self._proc.poll()

    def kill(self) -> None:
        with self._lock:
            if self.killed:
                return
            self.killed = True
        if self._kill_argv:
            # Killing the `docker run` client does NOT stop the container; this does.
            subprocess.run(self._kill_argv, capture_output=True, timeout=15, check=False)
        self._proc.kill()

    def close(self, grace_s: float = 2.0) -> None:
        """Release the pipes, give it grace_s to exit, else kill. Call once, at the end."""
        try:
            self._proc.stdin.close()  # EOF: a runner that has sent "done" exits on its own
        except OSError:
            pass
        try:
            self._proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            self.kill()
        for pipe in (self._proc.stdin, self._proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass
        self._proc.wait(timeout=15)
        self._stderr.close()

    def stderr_text(self, limit: int = 2000) -> str:
        """What the launcher itself printed (e.g. docker's own errors), for debugging."""
        self._stderr.seek(0)
        return self._stderr.read().decode("utf-8", errors="replace")[-limit:]


def docker(limits: Limits = Limits()) -> Process:
    name = f"cml-{uuid.uuid4().hex[:12]}"
    argv = [
        "docker", "run", "-i", "--rm", "--name", name,
        "--network", "none",
        "--read-only", "--tmpfs", f"/tmp:rw,size={limits.tmp_mb}m",
        "--memory", limits.memory, "--memory-swap", limits.memory,
        "--cpus", str(limits.cpus), "--pids-limit", str(limits.pids),
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        IMAGE,
    ]  # fmt: skip
    return Process(argv, kill_argv=["docker", "kill", name], name=name)


def local() -> Process:
    """TESTS ONLY. Not a sandbox."""
    return Process([sys.executable, "-I", "-u", str(RUNNER)], name="local")


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0


def build_image() -> None:
    subprocess.run(["docker", "build", "-q", "-t", IMAGE, str(HERE)], check=True,
                   capture_output=True)  # fmt: skip
