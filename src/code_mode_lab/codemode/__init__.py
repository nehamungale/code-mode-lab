"""Code mode: the model writes a Python program; it runs in a sandbox and calls tools over RPC.

normalize.py  model output -> one function whose last expression is returned
stubs.py      tool schemas -> typed Python stubs, the only API the program sees
runner.py     runs inside the container; speaks the line protocol (stdlib only)
sandbox.py    starts a runner: in Docker for real, as a local process for tests
bridge.py     the host side: validates every call, runs the real tool, enforces limits
"""
