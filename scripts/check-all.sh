#!/usr/bin/env bash
set -euo pipefail

# ---------------------------------------------------------------------------
# check-all.sh — Verificación automática y guardrails para agentes en RAG-Lab
#
# Variables opcionales:
#   ALLOWED_DIR     Prefijo(s) permitido(s) separados por coma para bloquear
#                   cambios fuera del módulo asignado a una tarea (tests/ queda
#                   permitido siempre por defecto junto con ALLOWED_DIR).
#                   Ejemplo: ALLOWED_DIR="rag_lab/cache"
#   RAG_LAB_PYTHON  Ruta explícita al intérprete Python del entorno.
# ---------------------------------------------------------------------------

REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd))"
cd "$REPO_ROOT"

resolve_python() {
    if [[ -n "${RAG_LAB_PYTHON:-}" ]] && [[ -x "${RAG_LAB_PYTHON}" ]]; then
        echo "${RAG_LAB_PYTHON}"
        return
    fi
    if command -v python >/dev/null 2>&1 && python -c "import pytest" >/dev/null 2>&1; then
        command -v python
        return
    fi
    if [[ -x "/Users/ajujo/miniconda3/envs/rag/bin/python" ]]; then
        echo "/Users/ajujo/miniconda3/envs/rag/bin/python"
        return
    fi
    command -v python3
}

PYTHON_BIN="$(resolve_python)"
BIN_DIR="$(dirname "$PYTHON_BIN")"

FAILURES=0
WARNINGS=0

section() {
    printf "\n=== %s ===\n" "$1"
}

pass() {
    printf "[PASS] %s\n" "$1"
}

warn() {
    printf "[WARN] %s\n" "$1"
    WARNINGS=$((WARNINGS + 1))
}

fail() {
    printf "[FAIL] %s\n" "$1"
    FAILURES=$((FAILURES + 1))
}

echo "RAG-Lab check-all.sh"
echo "Repo:   $REPO_ROOT"
echo "Python: $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

# ---------------------------------------------------------------------------
# 1. Comprobación opcional de alcance (ALLOWED_DIR)
# ---------------------------------------------------------------------------
section "1. Alcance de cambios (ALLOWED_DIR)"
if [[ -z "${ALLOWED_DIR:-}" ]]; then
    echo "[SKIP] ALLOWED_DIR no definida (sin restricción de módulo)."
else
    IFS=',' read -r -a ALLOWED_PREFIXES <<< "$ALLOWED_DIR"
    ALLOWED_PREFIXES+=("tests")
    CHANGED_FILES="$(
        {
            git diff --name-only
            git diff --cached --name-only
            git ls-files --others --exclude-standard
        } | awk 'NF && !seen[$0]++'
    )"

    OUT_OF_SCOPE=()
    while IFS= read -r file; do
        [[ -z "$file" ]] && continue
        allowed=0
        for raw_prefix in "${ALLOWED_PREFIXES[@]}"; do
            prefix="${raw_prefix#./}"
            prefix="${prefix%/}"
            [[ -z "$prefix" ]] && continue
            if [[ "$file" == "$prefix" ]] || [[ "$file" == "$prefix/"* ]]; then
                allowed=1
                break
            fi
        done
        if [[ "$allowed" -eq 0 ]]; then
            OUT_OF_SCOPE+=("$file")
        fi
    done <<< "$CHANGED_FILES"

    if [[ "${#OUT_OF_SCOPE[@]}" -gt 0 ]]; then
        printf "Archivos fuera de ALLOWED_DIR (%s + tests/):\n" "$ALLOWED_DIR"
        for f in "${OUT_OF_SCOPE[@]}"; do
            printf "  - %s\n" "$f"
        done
        fail "Se detectaron ${#OUT_OF_SCOPE[@]} archivo(s) fuera del alcance permitido."
    else
        pass "Todos los cambios están dentro de ALLOWED_DIR ($ALLOWED_DIR + tests/)."
    fi
fi

# ---------------------------------------------------------------------------
# 2. Comprobación de secretos hardcodeados en git diff
# ---------------------------------------------------------------------------
section "2. Secretos hardcodeados en git diff"
SECRET_HITS=0

check_diff_secrets() {
    local label="$1"
    shift
    local diff_output
    diff_output="$(git diff "$@" --unified=0 -- . ':!.env' ':!.env.*' 2>/dev/null || true)"
    [[ -z "$diff_output" ]] && return 0

    local current_file=""
    while IFS= read -r line; do
        if [[ "$line" == "+++ b/"* ]]; then
            current_file="${line#+++ b/}"
            continue
        fi
        # Solo líneas añadidas
        [[ "$line" != "+"* ]] && continue
        [[ "$line" == "+++"* ]] && continue
        local content="${line#+}"

        # Permitir marcadores explícitos o placeholders
        if [[ "$content" == *"pragma: allowlist secret"* ]] \
            || [[ "$content" == *"os.getenv"* ]] \
            || [[ "$content" == *"os.environ"* ]]; then
            continue
        fi

        if echo "$content" | grep -Eq '(sk-or-v1-[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)'; then
            printf "  [SECRET:%s] %s: patrón de clave/token detectado (contenido omitido)\n" "$label" "${current_file:-unknown}"
            SECRET_HITS=$((SECRET_HITS + 1))
            continue
        fi

        if echo "$content" | grep -Eiq '(api_key|secret_key|access_token|password)[[:space:]]*=[[:space:]]*["'\''][A-Za-z0-9_./+=-]{16,}["'\'']'; then
            if ! echo "$content" | grep -Eiq '(your-|example|dummy|placeholder|changeme|test_)'; then
                printf "  [SECRET:%s] %s: asignación literal sospechosa (contenido omitido)\n" "$label" "${current_file:-unknown}"
                SECRET_HITS=$((SECRET_HITS + 1))
            fi
        fi
    done <<< "$diff_output"
}

check_diff_secrets "unstaged"
check_diff_secrets "staged" --cached

if [[ "$SECRET_HITS" -gt 0 ]]; then
    fail "Se detectaron $SECRET_HITS posible(s) secreto(s) en git diff."
else
    pass "Sin secretos hardcodeados en git diff (staged y unstaged)."
fi

# ---------------------------------------------------------------------------
# 3. Sintaxis Python, linter y formato
# ---------------------------------------------------------------------------
section "3. Sintaxis Python, linter y formato"
if "$PYTHON_BIN" -m compileall -q rag_lab scripts tests; then
    pass "compileall OK en rag_lab/, scripts/ y tests/."
else
    fail "compileall detectó errores de sintaxis Python."
fi

RUFF_BIN=""
if [[ -x "$BIN_DIR/ruff" ]]; then
    RUFF_BIN="$BIN_DIR/ruff"
elif command -v ruff >/dev/null 2>&1; then
    RUFF_BIN="$(command -v ruff)"
fi

if [[ -n "$RUFF_BIN" ]]; then
    if "$RUFF_BIN" check rag_lab scripts tests; then
        pass "ruff check OK."
    else
        fail "ruff check reportó errores."
    fi

    # Formato incremental: comprobar solo archivos .py nuevos sin trackear para no
    # romper el gate por deuda de formato preexistente en archivos heredados.
    NEW_PY_FILES=()
    while IFS= read -r pyf; do
        [[ -n "$pyf" ]] && [[ -f "$pyf" ]] && NEW_PY_FILES+=("$pyf")
    done < <(git ls-files --others --exclude-standard -- 'rag_lab/*.py' 'rag_lab/**/*.py' 'scripts/*.py' 'tests/*.py' 'tests/**/*.py')

    if [[ "${#NEW_PY_FILES[@]}" -gt 0 ]]; then
        if "$RUFF_BIN" format --check "${NEW_PY_FILES[@]}"; then
            pass "ruff format --check OK en archivos nuevos."
        else
            fail "ruff format --check detectó archivos nuevos sin formatear."
        fi
    else
        pass "ruff format --check OK (sin archivos .py nuevos pendientes de formato)."
    fi
else
    warn "ruff no está instalado en este entorno; linter y formato omitidos."
fi

# ---------------------------------------------------------------------------
# 4. Comprobación de tipos (mypy / pyright)
# ---------------------------------------------------------------------------
section "4. Comprobación de tipos"
MYPY_BIN=""
PYRIGHT_BIN=""
if [[ -x "$BIN_DIR/mypy" ]]; then
    MYPY_BIN="$BIN_DIR/mypy"
elif command -v mypy >/dev/null 2>&1; then
    MYPY_BIN="$(command -v mypy)"
fi
if [[ -x "$BIN_DIR/pyright" ]]; then
    PYRIGHT_BIN="$BIN_DIR/pyright"
elif command -v pyright >/dev/null 2>&1; then
    PYRIGHT_BIN="$(command -v pyright)"
fi

if [[ -n "$MYPY_BIN" ]]; then
    if "$MYPY_BIN" rag_lab; then
        pass "mypy rag_lab OK."
    else
        fail "mypy rag_lab reportó errores de tipado."
    fi
elif [[ -n "$PYRIGHT_BIN" ]]; then
    if "$PYRIGHT_BIN" rag_lab; then
        pass "pyright rag_lab OK."
    else
        fail "pyright rag_lab reportó errores de tipado."
    fi
else
    warn "mypy/pyright no están instalados en este entorno; type-check omitido."
fi

# ---------------------------------------------------------------------------
# 5. Suite de tests unitarios / rápidos
# ---------------------------------------------------------------------------
section "5. Suite de tests rápidos (pytest)"
if "$PYTHON_BIN" -c "import pytest" >/dev/null 2>&1; then
    if CUDA_VISIBLE_DEVICES="" EMBEDDING_DEVICE=cpu RERANKER_DEVICE=cpu \
        "$PYTHON_BIN" -m pytest tests/ --ignore=tests/integration -q --tb=short; then
        pass "pytest (tests unitarios/rápidos) OK."
    else
        fail "pytest reportó fallos en la suite rápida."
    fi
else
    fail "pytest no está disponible en $PYTHON_BIN."
fi

# ---------------------------------------------------------------------------
# Resumen final
# ---------------------------------------------------------------------------
section "Resumen"
echo "Fallos:       $FAILURES"
echo "Advertencias: $WARNINGS"

if [[ "$FAILURES" -gt 0 ]]; then
    exit 1
fi
exit 0
