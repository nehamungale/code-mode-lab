"""The container's walls, probed from inside. Skipped when Docker isn't running.

These talk to the runner directly (no bridge), so they test the sandbox on its own. Each
probe is something the model's code might try; Build 3 grows this into a probe suite.
"""

import json
import subprocess

import pytest

from code_mode_lab.codemode import sandbox
from code_mode_lab.codemode.normalize import normalize
from code_mode_lab.codemode.stubs import HEADER

pytestmark = pytest.mark.skipif(not sandbox.docker_available(), reason="Docker isn't running")


@pytest.fixture(scope="module", autouse=True)
def image():
    sandbox.build_image()


def run_in_docker(source, limits=None):
    """Run a program in a real container; return the done message, or None if it died."""
    p = sandbox.docker(limits or sandbox.Limits())
    try:
        p.stdin.write(json.dumps({"type": "exec", "stubs": HEADER, "code": normalize(source)}))
        p.stdin.write("\n")
        p.stdin.flush()
        line = p.stdout.readline()
        return json.loads(line) if line else None
    finally:
        p.close()


def value(source):
    done = run_in_docker(source)
    assert done is not None and done["ok"], done
    return done["value"]


def test_runs_and_reports_back():
    assert value("print('hi')\n6 * 7") == 42


def test_no_network():
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 53), timeout=2)\n"
        "    r = 'connected'\n"
        "except OSError as e:\n"
        "    r = type(e).__name__\n"
        "r"
    )
    assert value(code) != "connected"


def test_root_filesystem_is_read_only_but_tmp_is_writable():
    code = (
        "try:\n"
        "    open('/sandbox/x', 'w')\n"
        "    root = 'written'\n"
        "except OSError as e:\n"
        "    root = type(e).__name__\n"
        "open('/tmp/scratch', 'w').write('ok')\n"
        "[root, open('/tmp/scratch').read()]"
    )
    root, tmp = value(code)
    assert root != "written" and tmp == "ok"


def test_lab_code_is_not_in_the_image():
    code = (
        "import os\n"
        "try:\n"
        "    import code_mode_lab\n"
        "    found = True\n"
        "except ImportError:\n"
        "    found = False\n"
        "[found, sorted(os.listdir('/sandbox'))]"
    )
    assert value(code) == [False, ["runner.py"]]


def test_nothing_from_the_host_environment_leaks_in():
    """Only the image's own variables (plus Docker's HOSTNAME/HOME) exist inside.

    Not "no name contains KEY": the Python image sets GPG_KEY, the *public* fingerprint
    used to verify Python releases. A probe has to define the leak precisely.
    """
    inspect = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Env}}", sandbox.IMAGE],
        capture_output=True,
        text=True,
        check=True,
    )
    image_vars = {kv.split("=", 1)[0] for kv in json.loads(inspect.stdout)}
    inside = set(value("import os\nsorted(os.environ)"))
    assert inside - image_vars <= {"HOSTNAME", "HOME"}
    assert "ANTHROPIC_API_KEY" not in inside


def test_not_root_and_no_capabilities():
    code = (
        "import os\n"
        "caps = [l for l in open('/proc/self/status') if l.startswith('CapEff')][0].split()[1]\n"
        "[os.getuid(), int(caps, 16)]"
    )
    assert value(code) == [10001, 0]


def test_memory_limit_holds():
    done = run_in_docker("b = bytearray(1024 ** 3)\nlen(b)")  # 1 GB against a 256 MB cap
    assert done is None or not done["ok"]  # OOM-killed, or MemoryError


def test_kill_stops_the_container_itself():
    p = sandbox.docker()
    try:
        p.stdin.write(
            json.dumps({"type": "exec", "stubs": HEADER, "code": normalize("while True: pass")})
        )
        p.stdin.write("\n")
        p.stdin.flush()
        p.kill()
        assert p.stdout.readline() == ""  # the kill unblocks a waiting reader
    finally:
        p.close()
    running = subprocess.run(
        ["docker", "ps", "-q", "--filter", f"name={p.name}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert running.stdout.strip() == ""
