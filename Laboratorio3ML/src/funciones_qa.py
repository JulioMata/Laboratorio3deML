"""Funciones reutilizables para los experimentos de QA y RAG del laboratorio."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from pypdf import PdfReader


def seleccionar_dispositivo() -> str:
    """Devuelve ``cuda`` cuando hay GPU disponible y ``cpu`` en caso contrario."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def crear_chunks(texto: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """Divide texto por palabras y valida que el solapamiento sea utilizable."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que cero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe estar entre 0 y chunk_size - 1")

    palabras = texto.split()
    paso = chunk_size - overlap
    return [
        " ".join(palabras[inicio : inicio + chunk_size])
        for inicio in range(0, len(palabras), paso)
        if palabras[inicio : inicio + chunk_size]
    ]


def extraer_texto_pdf(ruta_pdf: str | Path) -> tuple[str, int]:
    """Extrae el texto de todas las páginas de un PDF y devuelve texto y páginas."""
    ruta = Path(ruta_pdf)
    lector = PdfReader(str(ruta))
    paginas = []
    for numero, pagina in enumerate(lector.pages, start=1):
        texto = pagina.extract_text() or ""
        paginas.append(f"\n--- PÁGINA {numero} ---\n{texto}")
    return "".join(paginas), len(lector.pages)


def _candidatos_span(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    sequence_ids: list[int | None],
    max_answer_tokens: int = 35,
) -> tuple[int, int, float]:
    """Selecciona un span válido únicamente dentro de la secuencia de contexto."""
    start_probs = torch.softmax(start_logits, dim=-1)
    end_probs = torch.softmax(end_logits, dim=-1)
    longitud = len(sequence_ids)
    mejor: tuple[int, int, float] = (0, 0, 0.0)

    for inicio in range(longitud):
        if sequence_ids[inicio] != 1:
            continue
        for fin in range(inicio, min(longitud, inicio + max_answer_tokens)):
            if sequence_ids[fin] != 1:
                continue
            score = float((start_probs[inicio] * end_probs[fin]).item())
            if score > mejor[2]:
                mejor = (inicio, fin, score)
    return mejor


def responder_pregunta(
    pregunta: str,
    contexto: str,
    tokenizer: Any,
    model: Any,
    device: str | None = None,
    max_length: int = 384,
) -> dict[str, Any]:
    """Ejecuta QA extractivo y evita respuestas tomadas de la pregunta o de [CLS]."""
    dispositivo = device or seleccionar_dispositivo()
    entradas = tokenizer(
        pregunta,
        contexto,
        return_tensors="pt",
        truncation="only_second",
        max_length=max_length,
        return_offsets_mapping=True,
    )
    sequence_ids = entradas.sequence_ids(0)
    modelo_inputs = {
        clave: valor.to(dispositivo)
        for clave, valor in entradas.items()
        if clave != "offset_mapping"
    }
    with torch.no_grad():
        salidas = model(**modelo_inputs)

    inicio, fin, score = _candidatos_span(
        salidas.start_logits[0], salidas.end_logits[0], sequence_ids
    )
    if score == 0.0:
        return {"answer": "NO ENCONTRADA", "score": 0.0, "start": None, "end": None}

    tokens = modelo_inputs["input_ids"][0][inicio : fin + 1]
    respuesta = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return {"answer": respuesta, "score": score, "start": inicio, "end": fin}


def construir_indice_faiss(
    textos: list[str], embedder: Any
) -> tuple[Any, np.ndarray]:
    """Genera embeddings normalizados y construye un índice FAISS de producto interno."""
    embeddings = embedder.encode(textos, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embeddings)
    indice = faiss.IndexFlatIP(embeddings.shape[1])
    indice.add(embeddings)
    return indice, embeddings


def pipeline_rag(
    pregunta: str,
    chunks: list[str],
    indice: Any,
    embedder: Any,
    tokenizer: Any,
    model: Any,
    top_k: int = 2,
    device: str | None = None,
) -> dict[str, Any]:
    """Recupera los fragmentos más similares y aplica QA extractivo sobre ellos."""
    if not chunks:
        raise ValueError("El corpus no puede estar vacío")
    top_k_real = min(max(1, top_k), len(chunks))
    inicio = time.perf_counter()
    embedding_pregunta = embedder.encode([pregunta], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(embedding_pregunta)
    scores, indices = indice.search(embedding_pregunta, top_k_real)
    recuperados = [chunks[indice_chunk] for indice_chunk in indices[0]]
    tiempo_retriever = (time.perf_counter() - inicio) * 1000

    inicio_reader = time.perf_counter()
    candidatos = [
        responder_pregunta(pregunta, fragmento, tokenizer, model, device)
        for fragmento in recuperados
    ]
    mejor = max(candidatos, key=lambda candidato: candidato["score"])
    tiempo_reader = (time.perf_counter() - inicio_reader) * 1000
    return {
        "Pregunta": pregunta,
        "Respuesta Extraída": mejor["answer"],
        "Score QA": mejor["score"],
        "Docs Recuperados (Top-K)": top_k_real,
        "Similitud Cos": float(scores[0][0]),
        "Tiempo Retriever (ms)": tiempo_retriever,
        "Tiempo Reader (ms)": tiempo_reader,
        "Fragmentos": recuperados,
    }


def extraer_oracion_relevante(pregunta: str, texto: str) -> str:
    """Fallback transparente para inspección cualitativa, no un score de modelo."""
    oraciones = [o.strip() for o in re.split(r"(?<=[.!?])\s+", texto) if len(o.strip()) > 10]
    palabras_pregunta = set(re.findall(r"\w+", pregunta.lower()))
    return max(
        oraciones or ["NO ENCONTRADA"],
        key=lambda oracion: len(palabras_pregunta.intersection(re.findall(r"\w+", oracion.lower()))),
    )