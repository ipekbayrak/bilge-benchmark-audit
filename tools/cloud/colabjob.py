#!/usr/bin/env python3
"""colabjob -- auditable Colab job runner for the BİLGE project on top of Google's `colab` CLI.

Adapted from the `huber-arastirma` colabjob architecture with:
  * persistent named session (default: `bilge`) on A100 / L4 / H100 / T4,
  * `auth-hf`: uploads HF_TOKEN from local `.env` straight into remote
    `/root/.cache/huggingface/token` (chmod 600; never logged or echoed),
  * `sync`: syncs a local directory (e.g., `lm_eval_tasks/bilge_tr`) to the VM,
  * `run`: executes a local Python script on the VM with `OUT_DIR` preset,
    streams/returns stdout, brings back `OUT_DIR` as one SHA-256 verified tarball,
    extracts into `tools/cloud/results/<job>/`, and appends to `LEDGER.jsonl`,
  * `launch` / `status` / `fetch`: background execution for long GPU runs,
  * `usage` / `sessions` / `down`: runtime & compute-unit lifecycle controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
LEDGER = HERE / "LEDGER.jsonl"
RESULTS = HERE / "results"
MARK = "__COLABJOB_JSON__"
REMOTE_ROOT = os.environ.get("COLABJOB_REMOTE_ROOT", "/content/work")
DRIVE = os.environ.get("COLABJOB_DRIVE", "/content/drive/MyDrive")
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def find_colab_bin() -> str:
    env_bin = os.environ.get("COLABJOB_COLAB_BIN")
    if env_bin:
        return env_bin
    local_bin = Path.home() / ".local" / "bin" / "colab"
    if local_bin.exists():
        return str(local_bin)
    return "colab"


COLAB = find_colab_bin()


def sh(
    cmd: list[str],
    *,
    input_text: str | None = None,
    check: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        input=input_text,
        text=True,
        capture_output=True,
        check=check,
        timeout=timeout,
    )


def colab(args: list[str], session: str, **kw) -> subprocess.CompletedProcess:
    if args and args[0] in ("sessions", "version", "usage"):
        return sh([COLAB, *args], **kw)
    return sh([COLAB, args[0], "-s", session, *args[1:]], **kw)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_rev() -> str:
    try:
        return sh(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"], check=False).stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def ledger(entry: dict) -> None:
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_rev(), **entry}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def parse_marker(text: str) -> dict:
    for line in reversed(text.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise RuntimeError(
        "no result marker in remote output; last lines:\n"
        + "\n".join(text.splitlines()[-25:])
    )


def safe_extract(tgz: Path, dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    names = []
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(root) + os.sep) and target != root:
                raise RuntimeError(f"unsafe path in tarball: {m.name}")
            if m.issym() or m.islnk() or m.isdev():
                raise RuntimeError(f"refusing link/device in tarball: {m.name}")
            names.append(m.name)
        t.extractall(dest)
    return names


def read_hf_token(env_file: Path = DEFAULT_ENV_FILE) -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def colab_exec_code(session: str, code: str, timeout: float = 120.0, check: bool = True) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "snippet.py"
        f.write_text(code, encoding="utf-8")
        return colab(["exec", "--timeout", str(timeout), "-f", str(f)], session, check=check)


def push_hf_token(session: str, env_file: Path = DEFAULT_ENV_FILE) -> bool:
    token = read_hf_token(env_file)
    if not token:
        return False
    with tempfile.TemporaryDirectory() as td:
        tf = Path(td) / "hf_token"
        tf.write_text(token, encoding="utf-8")
        os.chmod(tf, 0o600)
        colab_exec_code(session, "import pathlib; pathlib.Path('/root/.cache/huggingface').mkdir(parents=True, exist_ok=True)")
        colab(["upload", str(tf), "/root/.cache/huggingface/token"], session)
        colab_exec_code(session, "import os; os.chmod('/root/.cache/huggingface/token', 0o600); print('HF token staged securely on VM.')")
    return True


PRELUDE = """
import os, sys, json, time, hashlib, tarfile, pathlib, subprocess
NAME = {name!r}
W = pathlib.Path({root!r}) / NAME
OUT_DIR = W / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ["OUT_DIR"] = str(OUT_DIR)
os.environ["WORK_ROOT"] = {root!r}
os.environ["DRIVE"] = {drive!r}
os.environ["JOB_NAME"] = NAME
_hf_tok_path = pathlib.Path("/root/.cache/huggingface/token")
if _hf_tok_path.exists() and not os.environ.get("HF_TOKEN"):
    os.environ["HF_TOKEN"] = _hf_tok_path.read_text(encoding="utf-8").strip()
sys.argv = [{script!r}] + {args!r}
"""

POSTLUDE = """
def _pack():
    tgz = W / "out.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(OUT_DIR, arcname="out")
    h = hashlib.sha256(tgz.read_bytes()).hexdigest()
    files = sorted(str(p.relative_to(OUT_DIR)) for p in OUT_DIR.rglob("*") if p.is_file())
    hw = {{}}
    try:
        hw["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        hw["gpu"] = ""
    hw["cpus"] = os.cpu_count()
    print({mark!r} + json.dumps({{"tgz": str(tgz), "sha256": h, "files": files, "hw": hw}}))
_pack()
"""


def build_program(name: str, script: Path, args: list[str]) -> str:
    pre = PRELUDE.format(
        name=name, root=REMOTE_ROOT, drive=DRIVE, script=script.name, args=args
    )
    body = script.read_text(encoding="utf-8")
    post = POSTLUDE.format(mark=MARK)
    return pre + "\n" + body + "\n" + post


def cmd_up(a) -> int:
    cp = sh([COLAB, "sessions"], check=False)
    if a.session in cp.stdout:
        print(f"session '{a.session}' already exists")
    else:
        gpu_candidates = [g.strip() for g in (a.gpu or "").split(",") if g.strip()] or [None]
        last_err = None
        for gpu in gpu_candidates:
            extra = []
            if gpu:
                extra += ["--gpu", gpu]
            if a.high_mem and gpu not in ("L4",):
                extra += ["--high-mem"]
            print(f"creating Colab session '{a.session}' ({' '.join(extra) or 'CPU'})...")
            res = subprocess.run([COLAB, "new", "-s", a.session, *extra])
            if res.returncode == 0:
                last_err = None
                break
            last_err = res.returncode
            print(f"GPU {gpu} unavailable (exit {res.returncode}), trying next candidate...")
        if last_err is not None:
            return last_err
    if a.drive:
        print("mounting Drive...")
        subprocess.run([COLAB, "drivemount", "-s", a.session], check=True)
    if not a.no_hf_auth:
        if push_hf_token(a.session):
            print("HF_TOKEN staged on VM (/root/.cache/huggingface/token, chmod 600).")
        else:
            print("Note: No local .env HF_TOKEN found; skipping HF token staging.")
    return 0


def cmd_auth_hf(a) -> int:
    if push_hf_token(a.session):
        print("OK: HF_TOKEN staged securely on VM.")
        return 0
    print("ERROR: HF_TOKEN not found in environment or .env", file=sys.stderr)
    return 1


def cmd_sync(a) -> int:
    src = Path(a.local_dir).resolve()
    if not src.is_dir():
        print(f"local directory not found: {src}", file=sys.stderr)
        return 2
    remote_dest = a.remote_dir or f"{REMOTE_ROOT}/{src.name}"
    with tempfile.TemporaryDirectory() as td:
        tgz = Path(td) / "sync.tgz"
        with tarfile.open(tgz, "w:gz") as t:
            for p in sorted(src.rglob("*")):
                if "__pycache__" in p.parts or p.suffix == ".pyc" or p.name == ".DS_Store":
                    continue
                t.add(p, arcname=str(p.relative_to(src)))
        remote_tgz = f"/tmp/sync_{src.name}.tgz"
        colab(["upload", str(tgz), remote_tgz], a.session)
        code = (
            "import pathlib, tarfile\n"
            f"dest = pathlib.Path({remote_dest!r})\n"
            "dest.mkdir(parents=True, exist_ok=True)\n"
            f"with tarfile.open({remote_tgz!r}) as t: t.extractall(dest)\n"
            "files = sorted(str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file())\n"
            "print(f'Synced {len(files)} files -> {dest}:', files)\n"
        )
        cp = colab_exec_code(a.session, code, timeout=120.0)
        sys.stdout.write(cp.stdout)
    return 0


def cmd_run(a) -> int:
    script = Path(a.script).resolve()
    if not script.exists():
        print(f"script not found: {script}", file=sys.stderr)
        return 2
    job_name = a.name or script.stem
    prog = build_program(job_name, script, a.args)
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / f"{script.stem}_wrapped.py"
        pf.write_text(prog, encoding="utf-8")
        t0 = time.time()
        cp = colab(["exec", "--timeout", str(a.timeout), "-f", str(pf)], a.session, check=False)
    sys.stdout.write(cp.stdout)
    if cp.returncode != 0:
        sys.stderr.write(cp.stderr)
        ledger({
            "job": job_name,
            "status": "failed",
            "script_sha256": sha256_file(script),
            "session": a.session,
        })
        return cp.returncode
    info = parse_marker(cp.stdout)
    dest = RESULTS / job_name
    dest.mkdir(parents=True, exist_ok=True)
    local_tgz = dest / "out.tgz"
    colab(["download", info["tgz"], str(local_tgz)], a.session)
    if sha256_file(local_tgz) != info["sha256"]:
        raise RuntimeError("tarball hash mismatch after download")
    safe_extract(local_tgz, dest)
    ledger({
        "job": job_name,
        "status": "ok",
        "seconds": round(time.time() - t0, 1),
        "script_sha256": sha256_file(script),
        "args": a.args,
        "session": a.session,
        "tgz_sha256": info["sha256"],
        "files": info["files"],
        "hw": info["hw"],
    })
    print(f"ok: {len(info['files'])} files -> {dest / 'out'}")
    return 0


def cmd_launch(a) -> int:
    """Launch a long-running script asynchronously on the Colab VM."""
    script = Path(a.script).resolve()
    if not script.exists():
        print(f"script not found: {script}", file=sys.stderr)
        return 2
    job_name = a.name or script.stem
    prog = build_program(job_name, script, a.args)
    remote_job_dir = f"{REMOTE_ROOT}/{job_name}"
    remote_script = f"{remote_job_dir}/job.py"
    remote_log = f"{remote_job_dir}/job.log"
    remote_pid = f"{remote_job_dir}/job.pid"
    remote_rc = f"{remote_job_dir}/job.rc"

    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "job.py"
        pf.write_text(prog, encoding="utf-8")
        colab_exec_code(
            a.session,
            f"import pathlib; pathlib.Path({remote_job_dir!r}).mkdir(parents=True, exist_ok=True)",
            timeout=60.0,
        )
        colab(["upload", str(pf), remote_script], a.session)

    launcher = (
        "import subprocess, pathlib\n"
        f"rc = pathlib.Path({remote_rc!r})\n"
        "if rc.exists(): rc.unlink()\n"
        f"cmd = f'python3 -u {remote_script} > {remote_log} 2>&1; echo $? > {remote_rc}'\n"
        f"p = subprocess.Popen(['bash', '-c', cmd], start_new_session=True)\n"
        f"pathlib.Path({remote_pid!r}).write_text(str(p.pid))\n"
        f"print('LAUNCHED job={job_name} pid=' + str(p.pid) + ' log={remote_log}')\n"
    )

    cp = colab_exec_code(a.session, launcher, timeout=60.0)
    sys.stdout.write(cp.stdout)
    ledger({
        "job": job_name,
        "status": "launched",
        "script_sha256": sha256_file(script),
        "args": a.args,
        "session": a.session,
    })
    return 0


def cmd_status(a) -> int:
    remote_job_dir = f"{REMOTE_ROOT}/{a.name}"
    code = (
        "import os, pathlib\n"
        f"d = pathlib.Path({remote_job_dir!r})\n"
        "pid_f, rc_f, log_f = d / 'job.pid', d / 'job.rc', d / 'job.log'\n"
        "state = 'unknown'\n"
        "if rc_f.exists():\n"
        "    state = f'finished (rc={rc_f.read_text().strip()})'\n"
        "elif pid_f.exists():\n"
        "    pid = int(pid_f.read_text().strip())\n"
        "    try:\n"
        "        os.kill(pid, 0)\n"
        "        state = f'running (pid={pid})'\n"
        "    except OSError:\n"
        "        state = f'exited_no_rc (pid={pid})'\n"
        "print('STATE:', state)\n"
        "if log_f.exists():\n"
        "    lines = log_f.read_text(encoding='utf-8', errors='replace').splitlines()\n"
        f"    print('--- LAST {a.tail} LINES ---')\n"
        f"    print('\\n'.join(lines[-{a.tail}:]))\n"
    )
    cp = colab_exec_code(a.session, code, timeout=60.0, check=False)
    sys.stdout.write(cp.stdout)
    sys.stderr.write(cp.stderr)
    return cp.returncode


def cmd_fetch(a) -> int:
    remote_job_dir = f"{REMOTE_ROOT}/{a.name}"
    cp = colab_exec_code(
        a.session,
        f"import pathlib; print(pathlib.Path({remote_job_dir + '/job.log'!r}).read_text(encoding='utf-8', errors='replace'))",
        timeout=60.0,
    )
    info = parse_marker(cp.stdout)
    dest = RESULTS / a.name
    dest.mkdir(parents=True, exist_ok=True)
    local_tgz = dest / "out.tgz"
    colab(["download", info["tgz"], str(local_tgz)], a.session)
    if sha256_file(local_tgz) != info["sha256"]:
        raise RuntimeError("tarball hash mismatch after download")
    safe_extract(local_tgz, dest)
    (dest / "job.log").write_text(cp.stdout, encoding="utf-8")
    ledger({
        "job": a.name,
        "status": "fetched",
        "session": a.session,
        "tgz_sha256": info["sha256"],
        "files": info["files"],
        "hw": info["hw"],
    })
    print(f"fetched: {len(info['files'])} files -> {dest / 'out'}")
    return 0


def cmd_usage(a) -> int:
    return subprocess.run([COLAB, "usage"]).returncode


def cmd_sessions(a) -> int:
    return subprocess.run([COLAB, "sessions"]).returncode


def cmd_down(a) -> int:
    return subprocess.run([COLAB, "stop", "-s", a.session]).returncode


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="colabjob", description=__doc__.split("\n")[0])
    p.add_argument("-s", "--session", default="bilge")
    sp = p.add_subparsers(dest="cmd", required=True)

    u = sp.add_parser("up", help="create/reuse session and stage HF token")
    u.add_argument("--gpu", default="A100", help="T4|L4|G4|A100|H100")
    u.add_argument("--high-mem", action="store_true")
    u.add_argument("--drive", action="store_true", help="also mount Google Drive")
    u.add_argument("--no-hf-auth", action="store_true")
    u.set_defaults(fn=cmd_up)

    ah = sp.add_parser("auth-hf", help="stage local .env HF_TOKEN on VM")
    ah.set_defaults(fn=cmd_auth_hf)

    sy = sp.add_parser("sync", help="upload a local directory to the VM")
    sy.add_argument("local_dir")
    sy.add_argument("--remote-dir", default=None)
    sy.set_defaults(fn=cmd_sync)

    r = sp.add_parser("run", help="run a local script synchronously and fetch OUT_DIR")
    r.add_argument("script")
    r.add_argument("args", nargs="*")
    r.add_argument("--name")
    r.add_argument("--timeout", type=float, default=0.0)
    r.set_defaults(fn=cmd_run)

    la = sp.add_parser("launch", help="launch a long script in background on VM")
    la.add_argument("script")
    la.add_argument("args", nargs="*")
    la.add_argument("--name")
    la.set_defaults(fn=cmd_launch)

    st = sp.add_parser("status", help="check background job status & log tail")
    st.add_argument("name")
    st.add_argument("--tail", type=int, default=30)
    st.set_defaults(fn=cmd_status)

    fe = sp.add_parser("fetch", help="download & verify outputs from a finished background job")
    fe.add_argument("name")
    fe.set_defaults(fn=cmd_fetch)

    us = sp.add_parser("usage", help="show Colab compute-unit balance")
    us.set_defaults(fn=cmd_usage)

    se = sp.add_parser("sessions", help="list active Colab sessions")
    se.set_defaults(fn=cmd_sessions)

    d = sp.add_parser("down", help="stop the Colab session")
    d.set_defaults(fn=cmd_down)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
