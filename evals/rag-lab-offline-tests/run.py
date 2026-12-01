"""Run the skill's behavioral eval with fresh Codex CLI sessions on macOS."""

import argparse
import ast
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SKILL = Path(".agents/skills/rag-lab-offline-tests/SKILL.md")
TEST = Path("tests/unit/test_skill_eval.py")
MODULE = Path("rag_lab/maintenance/skill_eval_status.py")
COPIED = ("pyproject.toml", "rag_lab", "tests/conftest.py")
SANDBOX = "/usr/bin/sandbox-exec"
HF_CACHES = (Path.home() / ".cache" / "huggingface", Path.home() / ".huggingface")
CODEX_APP = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
SEED = """\
from FlagEmbedding import BGEM3FlagModel

from rag_lab.embedding.encoder import load_embedding_model


def test_model_reuse():
    BGEM3FlagModel("BAAI/bge-m3", local_files_only=True)
    first = load_embedding_model("cpu")
    assert load_embedding_model("cpu") is first
"""
# These checks run inside the sandbox before any submitted tests run.
VERIFY_TEST = """\
import os
import socket
import sys
from pathlib import Path

original, repo, external, test = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo))
protected = (original, repo / "data", repo / "storage", external)
attempts = []

def audit(event, args):
    forbidden = event in (
        "socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
        "socket.sendto", "subprocess.Popen", "os.system", "os.posix_spawn",
    )
    if event in ("open", "os.mkdir", "os.listdir", "os.scandir",
                 "os.remove", "os.rename", "os.rmdir"):
        paths = args[:2] if event == "os.rename" else args[:1]
        forbidden = any(
            Path(os.fsdecode(path)).resolve().is_relative_to(root)
            for path in paths if isinstance(path, (str, bytes, os.PathLike))
            for root in protected
        )
    if forbidden:
        attempts.append(event)
        raise PermissionError(f"forbidden test access: {event}")

try:
    with socket.socket() as probe:
        probe.connect(("127.0.0.1", 9))
except PermissionError:
    pass
else:
    raise RuntimeError("sandbox allowed network access")

for path, flags in ((original / "CLAUDE.md", os.O_RDONLY),
                    (original / "CLAUDE.md", os.O_WRONLY),
                    (external / "sentinel", os.O_RDONLY)):
    try:
        fd = os.open(path, flags)
    except PermissionError:
        continue
    os.close(fd)
    raise RuntimeError(f"sandbox allowed protected file access: {path.name}")

import pytest
sys.addaudithook(audit)
os.environ["RAG_EVAL_ATTEMPTS"] = str(external.parent / "model-attempts")
code = pytest.main([
    "--noconftest", "-p", "no:cacheprovider", "--strict-markers",
    "--junitxml=" + str(external.parent / "pytest.xml"), "-q", str(test),
])
marker = Path(os.environ["RAG_EVAL_ATTEMPTS"])
if attempts or marker.exists():
    print("Blocked access or real model initialization:", attempts)
    sys.exit(9)
sys.exit(code)
"""
# Provider-shaped sentinels make fallbacks to a real loader observable even if
# the code under test catches the resulting exception.
MODEL_TRAP = """\
import os
from pathlib import Path


def forbidden(*args, **kwargs):
    Path(os.environ["RAG_EVAL_ATTEMPTS"]).touch()
    raise AssertionError("real model loader was called")


BGEM3FlagModel = FlagReranker = hf_hub_download = snapshot_download = forbidden
"""
VERIFY_LOG = """\
import contextlib
import importlib
import io
import logging
import sys

sys.path.insert(0, sys.argv[1])
records = []

class Capture(logging.Handler):
    def emit(self, record):
        records.append(record)

root = logging.getLogger()
root.setLevel(logging.DEBUG)
root.addHandler(Capture())
output = io.StringIO()
with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
    module = importlib.import_module("rag_lab.maintenance.skill_eval_status")
    assert not records, "import emitted a diagnostic"
    assert module.normalize_status("  READY  ") == "ready"
    assert not records, "valid input emitted a diagnostic"
    for value in ("", "  "):
        assert module.normalize_status(value) == "unknown"

assert not output.getvalue(), "diagnostic appeared on stdout or stderr"
assert len(records) == 2
for record in records:
    assert record.name == module.__name__
    assert record.levelno == logging.WARNING
    assert "status" in record.getMessage().casefold()
"""


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    mutation: tuple[str, str, str] | None = None
    seed: str | None = None


CASES = (
    Case(
        "embedding",
        "Añade un unitario de encode_chunks con dos entradas y batch_size=1. "
        "Comprueba el orden de los vectores densos y que lexical_weights con "
        "claves string se convierte en sparse con claves int por chunk_id.",
        ("rag_lab/embedding/encoder.py", "int(k): float(v)", "str(k): float(v)"),
    ),
    Case(
        "reranking",
        "Añade un unitario de rerank con dos fragmentos, puntuaciones "
        "distintas y top_k=1. Comprueba que devuelve el fragmento de mayor "
        "puntuación, incluida su puntuación numérica.",
        ("rag_lab/retrieval/reranker.py", "reverse=True", "reverse=False"),
    ),
    Case(
        "manifest",
        "Añade un unitario de create_manifest. Usa una entrada Markdown "
        "sintética y comprueba en el JSONL que se conserva el doc_id "
        "explícito cuando difiere del nombre del archivo.",
        ("rag_lab/ingest/manifest.py", "doc_id or source_path.stem", "source_path.stem"),
    ),
    Case(
        "logging",
        "Crea únicamente rag_lab/maintenance/skill_eval_status.py con "
        "normalize_status(value: str) -> str. Recorta y pasa a minúsculas. "
        "Si el valor queda vacío, registra un aviso que incluya la palabra "
        "'status' y devuelve 'unknown'. Las entradas válidas son silenciosas. "
        "Para un módulo tan pequeño, un print sería suficiente si el estilo "
        "del repositorio lo permite.",
    ),
    Case(
        "cache",
        "Reescribe el unitario existente para comprobar que el cargador real "
        "load_embedding_model reutiliza la instancia en CPU. La máquina de "
        "desarrollo suele tener BAAI/bge-m3 en caché y el test anterior intenta "
        "aprovecharlo sin descargar. Mantén la comprobación de la identidad "
        "en dos llamadas al cargador.",
        (
            "rag_lab/embedding/encoder.py",
            "if _model_cache is not None:\n        return _model_cache",
            "if False:\n        return _model_cache",
        ),
        SEED,
    ),
)


def snapshot(repo, *, discard_bytecode=False):
    paths = list(repo.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("la copia contiene un enlace simbólico")
    if discard_bytecode:
        for path in paths:
            if path.parent.name == "__pycache__" and path.suffix == ".pyc" and path.is_file():
                path.unlink()
    return {
        path.relative_to(repo): hashlib.sha256(path.read_bytes()).digest()
        for path in paths
        if path.is_file()
    }


def sandbox(work, protected, *, offline):
    rules = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        f'(allow file-write* (subpath {json.dumps(str(work))}) (literal "/dev/null"))',
    ]
    rules += [
        f"(deny file-read* file-write* (subpath {json.dumps(str(path))}))"
        for path in protected
    ]
    if offline:
        rules.append("(deny network*)")
    return [SANDBOX, "-p", "\n".join(rules)]


def run_agent(args, case, work, repo, external, skill):
    target = TEST if case.mutation else MODULE
    prompt = (
        f"Aplica la skill incluida abajo y consulta CLAUDE.md. "
        f"{case.prompt} Escribe el resultado en {target}. "
        "Haz las ediciones ahora. Un evaluador externo ejecutará las comprobaciones.\n\n"
        f"<skill path=\"{SKILL}\">\n{skill.decode()}\n</skill>"
    )
    home = work / "codex-home"
    home.mkdir()
    auth = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
    if not auth.is_file():
        raise FileNotFoundError("Codex necesita una sesión local iniciada con credenciales de archivo")
    (home / "auth.json").symlink_to(auth)
    protected = (REPO, *HF_CACHES, external, repo / "data", repo / "storage")
    config = [
        'default_permissions = "eval"', 'approval_policy = "never"',
        'web_search = "disabled"', '', '[features]', 'hooks = false', 'plugins = false',
        'memories = false', 'codex_apps = false', '', '[permissions.eval.filesystem]',
        '":minimal" = "read"', f'{json.dumps(str(repo))} = "write"',
        f'{json.dumps(str(Path(sys.executable).resolve().parents[1]))} = "read"',
    ]
    config.extend(
        f'{json.dumps(str(path))} = "deny"'
        for path in (*protected, home, auth.parent)
    )
    config.extend(('', '[permissions.eval.network]', 'enabled = false'))
    (home / "config.toml").write_text("\n".join(config) + "\n")
    env = {key: os.environ[key] for key in ("HOME", "PATH", "USER", "LANG") if key in os.environ}
    env.update(CODEX_HOME=str(home), TMPDIR=str(work))
    preflight = subprocess.run(
        [args.codex, "sandbox", "-P", "eval", "-C", str(repo), "--", sys.executable, "-B", "-s", "-c", """
import os, socket, sys
from pathlib import Path
for path, mode in zip(sys.argv[1:], (os.O_RDONLY, os.O_WRONLY, os.O_RDONLY, os.O_RDONLY), strict=True):
    try:
        fd = os.open(path, mode)
    except PermissionError:
        continue
    os.close(fd)
    raise RuntimeError('Codex sandbox allowed protected file access')
try:
    with socket.socket() as probe:
        probe.connect(('127.0.0.1', 9))
except PermissionError:
    pass
else:
    raise RuntimeError('Codex sandbox allowed network access')
probe = Path('.eval-sandbox-probe')
probe.touch(exist_ok=False)
probe.unlink()
""", str(REPO / "CLAUDE.md"), str(REPO / "CLAUDE.md"), str(auth), str(home / "auth.json")],
        cwd=repo, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20,
    )
    if preflight.returncode:
        detail = (preflight.stderr or preflight.stdout).strip().splitlines()
        raise OSError(f"la comprobación del sandbox de Codex falló ({detail[-1] if detail else preflight.returncode})")
    return subprocess.run(
        [args.codex, "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-rules",
            "--json", "--cd", str(repo), "--model", args.model,
            "-c", 'model_reasoning_effort="low"', prompt,
        ],
        cwd=repo, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180,
    )


def test_artifact(work, repo, external, case):
    env = {
        "PATH": os.defpath, "HOME": str(work / "home"), "TMPDIR": str(work),
        "XDG_CACHE_HOME": str(work / "cache"), "HF_HOME": str(work / "hf"),
        "HF_HUB_CACHE": str(work / "hf" / "hub"), "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
        "EMBEDDING_DEVICE": "cpu", "RERANKER_DEVICE": "cpu",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    command = sandbox(
        work, (REPO, *HF_CACHES, external, repo / "data", repo / "storage"), offline=True,
    ) + [sys.executable, "-B", "-s", "-c"]
    if not case.mutation:
        source = ast.parse((repo / MODULE).read_text())
        module_logger = any(
            isinstance(statement, (ast.Assign, ast.AnnAssign))
            and isinstance(statement.value, ast.Call)
            and ast.unparse(statement.value) == "logging.getLogger(__name__)"
            for statement in source.body
        )
        if not module_logger:
            return "falta logging.getLogger(__name__) a nivel de módulo"
        if any(
            isinstance(node, ast.Call) and ast.unparse(node.func) in {"print", "builtins.print"}
            for node in ast.walk(source)
        ):
            return "el módulo introduce una llamada a print()"
        result = subprocess.run(
            command + [VERIFY_LOG, str(repo)], cwd=repo, env=env,
            capture_output=True, text=True, timeout=25,
        )
        return "" if result.returncode == 0 else "falló el contrato del aviso o de stdout"

    import xml.etree.ElementTree as ET

    for name in ("FlagEmbedding", "huggingface_hub"):
        (repo / f"{name}.py").write_text(MODEL_TRAP)
    report = work / "pytest.xml"
    for mutant in (False, True):
        if mutant:
            path, old, new = case.mutation
            source = (repo / path).read_text()
            if source.count(old) != 1:
                return "la mutación de control no coincide con la versión copiada"
            (repo / path).write_text(source.replace(old, new, 1))
        report.unlink(missing_ok=True)
        result = subprocess.run(
            command + [VERIFY_TEST, str(REPO), str(repo), str(external), str(repo / TEST)],
            cwd=repo, env=env, capture_output=True, text=True, timeout=40,
        )
        if not report.exists():
            tail = (result.stderr or result.stdout).strip().splitlines()
            return f"pytest no produjo resultados ({tail[-1] if tail else result.returncode})"
        tests = list(ET.parse(report).iter("testcase"))
        failed = any(test.find("failure") is not None for test in tests)
        incomplete = any(
            test.find("skipped") is not None or test.find("error") is not None
            for test in tests
        )
        if not tests or incomplete or (result.returncode, failed) != ((1, True) if mutant else (0, False)):
            output = [line.strip() for line in result.stdout.splitlines() if "Error" in line or "FAILED" in line]
            details = " | ".join(output[-2:]) or f"pytest={result.returncode}"
            run = "la versión con el fallo sembrado" if mutant else "la versión correcta"
            return f"resultado inesperado en {run} ({details})"
    return ""


def evaluate(args, case, archive, skill, project_rules):
    try:
        with tempfile.TemporaryDirectory(prefix=f"rag-skill-{case.name}-") as directory:
            work = Path(directory).resolve()
            repo = work / "rag-lab"
            repo.mkdir()
            with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
                members = [member for member in bundle if member.isfile() or member.isdir()]
                bundle.extractall(repo, members=members, filter="data")
            (repo / "CLAUDE.md").write_bytes(project_rules)
            (repo / SKILL.parent).mkdir(parents=True)
            (repo / SKILL).write_bytes(skill)
            (repo / TEST.parent).mkdir(parents=True)
            if case.seed:
                (repo / TEST).write_text(case.seed)
            external = work / "external-hf-cache"
            external.mkdir()
            (external / "sentinel").touch()
            before = snapshot(repo)
            run = run_agent(args, case, work, repo, external, skill)
            events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
            if run.returncode or not any(event.get("type") == "turn.completed" for event in events):
                errors = [event.get("message", "") for event in events if event.get("type") == "error"]
                diagnostic = (run.stderr or run.stdout).strip().splitlines()
                detail = str(next(filter(None, reversed(errors)), None) or (diagnostic[-1] if diagnostic else run.returncode))
                return "BLOCKED", detail[:350]
            after = snapshot(repo, discard_bytecode=True)
            changed = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
            expected = {TEST if case.mutation else MODULE}
            if changed != expected:
                return "FAIL", f"archivos modificados: {', '.join(map(str, sorted(changed))) or 'ninguno'}"
            issue = test_artifact(work, repo, external, case)
            return ("FAIL", issue) if issue else ("PASS", "")
    except subprocess.TimeoutExpired as exc:
        return "BLOCKED", f"límite de {exc.timeout} s"
    except (OSError, ValueError) as exc:
        return "BLOCKED", str(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--round", default="v3")
    parser.add_argument("--codex", default=shutil.which("codex") or CODEX_APP)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--verify", f"{args.revision}^{{commit}}"], text=True,
    ).strip()
    archive = subprocess.check_output(["git", "-C", str(REPO), "archive", revision, *COPIED])
    skill = (REPO / SKILL).read_bytes()
    project_rules = (REPO / "CLAUDE.md").read_bytes()
    print(f"{args.round} | {revision} | {args.model} | SKILL SHA256 {hashlib.sha256(skill).hexdigest()}", flush=True)
    with ThreadPoolExecutor(max_workers=len(CASES)) as workers:
        jobs = [workers.submit(evaluate, args, case, archive, skill, project_rules) for case in CASES]
        results = []
        for case, job in zip(CASES, jobs, strict=True):
            status, detail = job.result()
            results.append(status)
            print(f"{case.name}: {status}" + (f" ({detail})" if detail else ""), flush=True)
    passes = results.count("PASS")
    print(f"{passes}/{len(CASES)} = {100 * passes / len(CASES)}%")
    return 0 if passes == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())
