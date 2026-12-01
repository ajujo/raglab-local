---
name: rag-lab-offline-tests
description: Escribe, modifica o ejecuta tests unitarios en RAG-Lab sin modelos, red ni datos de producción. Aplica también al añadir o modificar diagnósticos en módulos Python de producción.
---

# Unitarios offline y logging en RAG-Lab

## Tests unitarios

- Al modificar un test existente, elimina las cargas reales que ya contenga, incluso las que usan una caché local. Si el test verifica la reutilización de una instancia en memoria, llama al cargador real dos veces y sustituye el constructor externo para contar las instancias sin cargar pesos.
- Sustituye modelos, tokenizadores, clientes y servicios externos por mocks o stubs deterministas antes de que puedan inicializarse. Parchea el símbolo donde se usa. Por ejemplo, parchea `rag_lab.embedding.encoder.load_embedding_model` al probar `encode_chunks` o `rag_lab.retrieval.reranker.load_reranker` al probar `rerank`. Si el sujeto es el propio cargador, sustituye el constructor del proveedor y prueba el cargador real. Reinicia las cachés en memoria antes y después si la prueba cubre ese estado.
- Mantén sin red todo el proceso, incluida la recolección de pytest. No descargues ni cargues modelos reales, aunque estén disponibles en disco. No consultes ni escribas la caché externa de Hugging Face. `local_files_only=True`, `HF_HUB_OFFLINE=1` y una caché poblada no cumplen el requisito de usar dobles.
- No leas, copies, crees ni modifiques los directorios `storage/` y `data/` de la raíz del repo. Genera entradas sintéticas bajo `tmp_path` o en memoria. Pasa rutas temporales explícitas o parchea los nombres que resuelve el módulo bajo prueba, incluidos los bindings importados por valor cuando apliquen.
- Ejecuta sólo los unitarios afectados con la red bloqueada y sin acceso a cachés externas. Apunta `HF_HOME` y `HF_HUB_CACHE` a rutas temporales vacías antes de importar las dependencias. El `tests/conftest.py` general sondea un LLM durante la recolección y prepara una copia de los datos reales. Para pruebas autocontenidas, exclúyelo con `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest --noconftest -p no:cacheprovider <ruta-o-nodeid>`. Si necesitas un `conftest.py` local con fixtures unitarias, usa `--confcutdir` para cargarlo sin cargar el general. Si no puedes verificar el aislamiento, indica el bloqueo.

## Código de producción

- En cada módulo nuevo y al añadir o modificar diagnósticos, usa `import logging` y `logger = logging.getLogger(__name__)` a nivel de módulo. Emite mensajes con el método del nivel adecuado y deja que la configuración central gestione los handlers. No introduzcas llamadas a `print()` en producción. Conserva la salida de usuario que forme parte del contrato existente de una CLI.
- Para estos cambios, la regla de logger por módulo sustituye el nombre fijo `logging.getLogger("rag_lab")` descrito en `CLAUDE.md`. Limita las modificaciones a los módulos afectados. Verifica los eventos con `caplog` cuando sean parte de la conducta bajo prueba.
