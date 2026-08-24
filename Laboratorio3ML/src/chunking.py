# -*- coding: utf-8 -*-
import re

def crear_chunks(texto, chunk_size=300, overlap=50):
    """Segmenta un texto en bloques de palabras con solapamiento."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que cero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe estar entre 0 y chunk_size - 1")

    palabras = texto.split()
    chunks = []
    i = 0
    while i < len(palabras):
        chunk = " ".join(palabras[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        if i + chunk_size >= len(palabras):
            break
        i += chunk_size - overlap
    return chunks

def extraer_oracion_relevante(pregunta, texto_chunk):
    """Fallback: Extrae la oración que contiene mayor coincidencia léxica con la pregunta."""
    oraciones = [o.strip() for o in re.split(r'(?<=[.!?]) +', texto_chunk) if len(o.strip()) > 10]
    stopwords = {'qué', 'cuántos', 'de', 'la', 'el', 'en', 'los', 'las', 'un', 'una', 'se', 'por', 'con', 'durante', 'quiénes', 'dónde'}
    palabras_q = set(re.findall(r'\w+', pregunta.lower())) - stopwords

    mejor_oracion = texto_chunk[:150] + "..."
    max_coincidencias = 0

    for oracion in oraciones:
        palabras_o = set(re.findall(r'\w+', oracion.lower()))
        coincidencias = len(palabras_q.intersection(palabras_o))
        if coincidencias > max_coincidencias:
            max_coincidencias = coincidencias
            mejor_oracion = oracion

    return mejor_oracion