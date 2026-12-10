"""Modo chat interactivo para RAG-Lab.

Permite conversaciones continuas con:
- Filtrado por documento (/docs)
- Historial de conversación
- Comandos internos (/help, /clear, /mode, /temp, /topk, /quit)
- Indicadores de fuentes
- HyDE, query rewriting y feedback loop integrados
"""

import logging
import sys
from typing import Dict, List, Optional, Tuple

from rich.console import Console

from rag_lab.config import (
    EMBEDDING_DEVICE,
    LLM_TEMPERATURE,
    RERANK_TOP_K,
    RERANKER_DEVICE,
    RETRIEVAL_TOP_K,
    SOURCES,
)
from rag_lab.exceptions import LLMContextOverflowError
from rag_lab.feedback.store import parse_feedback_answer, record_response_feedback
from rag_lab.performance.report import generate_report, save_report_json
from rag_lab.query_engine import QueryRequest, QueryResult, QueryStores, run_query
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.fts_store import FTSStore
from rag_lab.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)
console = Console()


class ChatSession:
    """Sesión de chat con historial y configuración dinámica."""

    def __init__(self, profile: bool = False, use_cache: bool = True):
        self.history: List[Dict[str, str]] = []
        self.active_docs: Optional[List[str]] = None  # None = todos
        self.mode: str = "standard"  # fast, standard, hyde
        self.temperature: float = LLM_TEMPERATURE
        self.top_k: int = RETRIEVAL_TOP_K
        self.rerank_top_k: int = RERANK_TOP_K
        self.embedding_device: str = EMBEDDING_DEVICE
        self.reranker_device: str = RERANKER_DEVICE
        self.profile: bool = profile
        self.use_cache: bool = use_cache
        self._last_result: Optional[QueryResult] = None

        # Flags de mejora del chat
        self.hyde_enabled: bool = False
        self.rewrite_enabled: bool = False
        self.feedback_enabled: bool = True

        # Inicializar almacenes
        self.vector_store = VectorStore()
        self.fts_store = FTSStore()
        self.doc_store = DocStore()
        try:
            self.vector_store.initialize()
            self.fts_store.initialize()
            self.doc_store.initialize()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Cerrar los almacenes asociados a la sesión."""
        for store in (
            getattr(self, "vector_store", None),
            getattr(self, "fts_store", None),
            getattr(self, "doc_store", None),
        ):
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()

    def _get_doc_ids(self) -> Optional[List[str]]:
        """Obtener IDs de documentos activos."""
        if self.active_docs is None:
            return None
        return self.active_docs

    def _filter_results(self, results: List[dict]) -> List[dict]:
        """Filtrar resultados por documentos activos."""
        if self.active_docs is None:
            return results
        return [r for r in results if r.get("doc_id") in self.active_docs]

    def _run_query(self, question: str) -> Tuple[str, List[str], object, List[dict]]:
        """Ejecutar una consulta RAG y devolver (respuesta, fuentes, verification, chunks)."""
        rerank_top_k = getattr(self, "rerank_top_k", RERANK_TOP_K)
        request = QueryRequest(
            question=question,
            hyde=getattr(self, "hyde_enabled", False),
            rewrite=getattr(self, "rewrite_enabled", False),
            fast=getattr(self, "mode", "standard") == "fast",
            retrieval_top_k=getattr(self, "top_k", RETRIEVAL_TOP_K),
            rerank_top_k=rerank_top_k,
            context_top_k=rerank_top_k,
            doc_ids=self._get_doc_ids(),
            embedding_device=getattr(self, "embedding_device", EMBEDDING_DEVICE),
            reranker_device=getattr(self, "reranker_device", RERANKER_DEVICE),
            temperature=getattr(self, "temperature", LLM_TEMPERATURE),
            use_cache=getattr(self, "use_cache", True),
            cache_namespace="chat",
            profile=getattr(self, "profile", False),
        )
        stores = QueryStores(
            vector_store=self.vector_store,
            fts_store=self.fts_store,
            doc_store=self.doc_store,
            cache=getattr(self, "cache", None),
        )
        result = run_query(request, stores)
        self._last_result = result

        if not result.retrieved_chunks:
            return "No se encontraron resultados relevantes.", [], None, []

        effective_chunks = self._filter_results(result.chunks)
        sources = list({r.get("doc_id", "desconocido") for r in effective_chunks})
        if result.verification is None:
            return (
                result.response or "No se pudo generar una respuesta.",
                sources,
                None,
                effective_chunks,
            )

        return result.verification.response, sources, result.verification, effective_chunks

    def handle_command(self, command: str, *args) -> Optional[str]:
        """Manejar comandos internos."""
        cmd = command.lower().lstrip("/")

        if cmd == "help":
            return self._help_text()
        elif cmd == "clear":
            self.history.clear()
            return "Historial limpiado."
        elif cmd == "docs":
            if not args:
                active = self.active_docs or ["todos"]
                return f"Documentos activos: {', '.join(active)}"
            doc_list = args[0].split(",")
            if args[0].lower() == "all":
                self.active_docs = None
                return f"Mostrando todos los documentos ({len(SOURCES)} fuentes)"
            self.active_docs = [d.strip() for d in doc_list]
            return f"Documentos activos: {', '.join(self.active_docs)}"
        elif cmd == "mode":
            if args:
                mode = args[0].lower()
                if mode in ("fast", "standard", "hyde"):
                    self.mode = mode
                    # Backward compatibility: /mode hyde also enables hyde_enabled
                    if mode == "hyde":
                        self.hyde_enabled = True
                    elif mode == "standard":
                        self.hyde_enabled = False
                    return f"Modo cambiado a: {mode}"
                return "Modo inválido. Opciones: fast, standard, hyde"
            return f"Modo actual: {self.mode}"
        elif cmd == "temp":
            if args:
                try:
                    self.temperature = float(args[0])
                    return f"Temperatura: {self.temperature}"
                except ValueError:
                    return "Valor inválido. Debe ser un número (ej. 0.1)"
            return f"Temperatura actual: {self.temperature}"
        elif cmd == "topk":
            if args:
                try:
                    self.top_k = int(args[0])
                    return f"Top-k: {self.top_k}"
                except ValueError:
                    return "Valor inválido. Debe ser un número entero."
            return f"Top-k actual: {self.top_k}"
        elif cmd == "hyde":
            if not args:
                return f"HyDE: {'activado' if self.hyde_enabled else 'desactivado'}"
            val = args[0].lower()
            if val == "on":
                self.hyde_enabled = True
                return "HyDE activado: las consultas usarán hipótesis generadas por el LLM."
            elif val == "off":
                self.hyde_enabled = False
                return "HyDE desactivado."
            return "Uso: /hyde [on|off]"
        elif cmd == "rewrite":
            if not args:
                return f"Query rewriting: {'activado' if self.rewrite_enabled else 'desactivado'}"
            val = args[0].lower()
            if val == "on":
                self.rewrite_enabled = True
                return "Query rewriting activado: las preguntas se reformularán para mejorar la recuperación."
            elif val == "off":
                self.rewrite_enabled = False
                return "Query rewriting desactivado."
            return "Uso: /rewrite [on|off]"
        elif cmd == "feedback":
            if not args:
                return f"Feedback: {'activado' if self.feedback_enabled else 'desactivado'}"
            val = args[0].lower()
            if val == "on":
                self.feedback_enabled = True
                return "Feedback activado."
            elif val == "off":
                self.feedback_enabled = False
                return "Feedback desactivado."
            return "Uso: /feedback [on|off]"
        elif cmd == "cache":
            use_cache = getattr(self, "use_cache", True)
            if not args:
                return f"Caché: {'activada' if use_cache else 'desactivada'}"
            val = args[0].lower()
            if val == "on":
                self.use_cache = True
                return "Caché activada: las consultas reutilizarán resultados de recuperación en caché."
            elif val == "off":
                self.use_cache = False
                return "Caché desactivada."
            return "Uso: /cache [on|off]"
        elif cmd in ("quit", "exit", "bye"):
            return "__QUIT__"
        else:
            return f"Comando desconocido: /{cmd}. Escribe /help para ver los comandos disponibles."

    def _help_text(self) -> str:
        return """
Comandos disponibles:
  /help          - Muestra esta ayuda
  /clear         - Limpia el historial de conversación
  /docs <docs>   - Filtra documentos (ej. /docs doc1,doc2 o /docs all)
  /mode <modo>   - Cambia modo: fast, standard, hyde
  /temp <valor>  - Cambia temperatura del LLM (ej. /temp 0.1)
  /topk <n>      - Cambia número de chunks (ej. /topk 20)
  /hyde [on|off] - Activa/desactiva HyDE (hipótesis con LLM)
  /rewrite [on|off] - Activa/desactiva query rewriting
  /feedback [on|off] - Activa/desactiva prompt de feedback
  /cache [on|off] - Activa/desactiva caché de recuperación
  /quit           - Sale del chat
"""

    def _collect_feedback(
        self,
        question: str,
        rewritten_query: str | None,
        hyde_used: bool,
        chunks: list[dict],
        final_score: float,
        score_level: str,
    ) -> None:
        """Prompt al usuario por feedback y guardar en FeedbackStore (docstore.sqlite)."""
        console.print("\n¿Esta respuesta fue útil? [s/n] (Enter para omitir): ", end="")
        try:
            answer = sys.stdin.readline()
        except (EOFError, KeyboardInterrupt):
            return

        useful = parse_feedback_answer(answer)
        if useful is None:
            return

        record_response_feedback(
            question=question,
            chunks=chunks,
            useful=useful,
            source="cli_chat",
            pipeline_variant=self.mode,
            final_score=final_score,
            score_level=score_level,
            hyde_used=hyde_used,
            rewritten_query=rewritten_query,
        )
        if useful:
            console.print("[bold green]✅ Feedback guardado: Útil[/bold green]")
        else:
            console.print("[bold yellow]⚠️ Feedback guardado: No útil[/bold yellow]")

    def chat_loop(self):
        """Bucle principal del chat."""
        console.print("[bold cyan]🔒 Chat RAG-Lab iniciado[/bold cyan]")
        console.print(f"[dim]Documentos disponibles: {len(SOURCES)} fuentes[/dim]")
        console.print(
            f"[dim]Estado: HyDE={'ON' if self.hyde_enabled else 'OFF'}, "
            f"Rewriting={'ON' if self.rewrite_enabled else 'OFF'}, "
            f"Feedback={'ON' if self.feedback_enabled else 'OFF'}, "
            f"Caché={'ON' if getattr(self, 'use_cache', True) else 'OFF'}[/dim]"
        )
        console.print("[dim]Escribe /help para ver los comandos disponibles.[/dim]")
        console.print("[dim]Escribe tu pregunta o un comando con /[/dim]\n")

        while True:
            try:
                user_input = console.input("[bold green]You:[/bold green] ")
            except (EOFError, KeyboardInterrupt):
                console.print("\n[bold yellow]👋 Chat finalizado.[/bold yellow]")
                return

            user_input = user_input.strip()
            if not user_input:
                continue

            # Comandos internos
            if user_input.startswith("/"):
                parts = user_input.split(maxsplit=1)
                cmd = parts[0]
                args = parts[1].split() if len(parts) > 1 else []
                result = self.handle_command(cmd, *args)

                if result == "__QUIT__":
                    console.print("[bold yellow]👋 Chat finalizado.[/bold yellow]")
                    return
                elif result:
                    console.print(f"[dim]{result}[/dim]")
                continue

            # Consulta normal
            console.print("[dim]Buscando...[/dim]")
            try:
                response, sources, verification, chunks = self._run_query(user_input)
            except LLMContextOverflowError as exc:
                console.print(f"[bold red]⚠️ Context Error:[/bold red] {exc}")
                continue

            last_result = getattr(self, "_last_result", None)
            if last_result is not None and last_result.cache_hit:
                cache_key_short = last_result.cache_key[:12] if last_result.cache_key else ""
                console.print(
                    f"[dim]cache hit · key={cache_key_short}… · corpus={last_result.corpus_fingerprint}[/dim]"
                )

            # Si no hay resultados, saltar feedback
            if verification is None:
                console.print(f"\n[bold magenta]🤖 RAG-Lab:[/bold magenta] {response}")
                continue

            # Mostrar respuesta y fuentes
            console.print(f"\n[bold magenta]🤖 RAG-Lab:[/bold magenta] {response}")

            # Mostrar advertencias si las hay
            warnings = verification.get_warnings()
            for warning in warnings:
                console.print(f"[bold yellow]⚠️ {warning}[/bold yellow]")

            # Mostrar bloque de verificación
            console.print(f"\n{verification.format_verification_block()}")

            if sources:
                console.print(f"[dim]Fuentes: {', '.join(sources)}[/dim]")

            if getattr(self, "profile", False) and last_result is not None:
                console.print(f"\n{generate_report(last_result.phase_durations)}")
                save_report_json(last_result.phase_durations)

            # Feedback prompt
            if self.feedback_enabled:
                self._collect_feedback(
                    question=user_input,
                    rewritten_query=None,
                    hyde_used=self.hyde_enabled,
                    chunks=chunks,
                    final_score=verification.score_result.final_score,
                    score_level=verification.score_result.confidence_level.value,
                )

            console.print()


def run_chat(
    cpu_embedding: bool = False,
    cpu_reranker: bool = False,
    profile: bool = False,
    no_cache: bool = False,
) -> None:
    """Ejecutar el modo chat interactivo."""
    session = ChatSession(profile=profile, use_cache=not no_cache)

    if cpu_embedding:
        session.embedding_device = "cpu"
    if cpu_reranker:
        session.reranker_device = "cpu"

    try:
        session.chat_loop()
    finally:
        close_fn = getattr(session, "close", None)
        if callable(close_fn):
            close_fn()
