"""Ejecucion reproducible del laboratorio QA, RAG y comparacion de modelos."""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

from src.chunking import crear_chunks
from src.embeddings import VectorStoreManager
from src.pdf_loader import cargar_pdf_como_chunks
from src.qa_engine import QAEngine


MODELOS_QA = [
    "PlanTL-GOB-ES/roberta-base-bne-sqac",
    "Recognai/bert-base-spanish-wwm-cased-xquad",
    "mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es",
]

CONTEXTO_UES = """
La Universidad de El Salvador (UES) fue fundada el 16 de febrero de 1841 por iniciativa del Presidente Juan Jose Canas y el presbitero Crisanto Salazar. En sus primeros anos, la UES ofrecio programas academicos de derecho, medicina y teologia. Durante la dictadura del general Maximiliano Hernandez Martinez en la decada de 1930, la universidad se convirtio en un foco de oposicion y resistencia estudiantil. Posteriormente, durante la guerra civil salvadorena (1980-1992), la UES fue objeto de constante represion militar, incluyendo intervenciones armadas y el cierre de sus instalaciones. En la actualidad, la Universidad de El Salvador cuenta con una matricula que supera los 60,000 estudiantes distribuidos en su sede central de San Salvador y sus facultades multidisciplinarias en Santa Ana, San Miguel y San Vicente.
"""

PREGUNTAS_UES = [
    "En que fecha se fundo la Universidad de El Salvador?",
    "Quienes impulsaron la fundacion de la UES?",
    "Que programas academicos se ofrecian al inicio?",
    "Que papel tuvo la UES durante la dictadura de Maximiliano Hernandez Martinez?",
    "En que decada ocurrio esa dictadura?",
    "Que ocurrio con la UES durante la guerra civil?",
    "Entre que anos ocurrio la guerra civil salvadorena?",
    "Cuantos estudiantes tiene actualmente la UES?",
    "En que ciudades tiene facultades multidisciplinarias?",
    "Cual es la sede central de la UES?",
]


def preparar_chunks(texto, chunk_size=300, overlap=50):
    return crear_chunks(texto, chunk_size=chunk_size, overlap=overlap)


def responder_rag(pregunta, chunks, device="cpu", top_k=2, qa_engine=None):
    """Indexa los fragmentos, recupera top-k y extrae la respuesta."""
    vector_store = VectorStoreManager(device=device)
    vector_store.indexar_chunks(chunks)
    retrieved, retrieval_scores = vector_store.buscar(pregunta, top_k=top_k)
    engine = qa_engine or QAEngine(device=device)
    response, qa_score = engine.extraer_respuesta_robusta(pregunta, retrieved)
    return response, qa_score, retrieved, retrieval_scores


def evaluar_preguntas(contexto, preguntas, device, chunk_size=300, overlap=50, top_k=2, engine=None):
    chunks = preparar_chunks(contexto, chunk_size, overlap)
    store = VectorStoreManager(device=device)
    store.indexar_chunks(chunks)
    engine = engine or QAEngine(device=device)
    rows = []
    for question in preguntas:
        started = time.perf_counter()
        retrieved, retrieval_scores = store.buscar(question, top_k=top_k)
        answer, qa_score = engine.extraer_respuesta_robusta(question, retrieved)
        rows.append({
            "Pregunta": question,
            "Respuesta": answer,
            "Score QA": qa_score,
            "Similitud Coseno": float(retrieval_scores[0]) if len(retrieval_scores) else 0.0,
            "Fragmentos recuperados": len(retrieved),
            "Tiempo (ms)": (time.perf_counter() - started) * 1000,
            "Chunk size": chunk_size,
            "Overlap": overlap,
        })
    return pd.DataFrame(rows)


def comparar_modelos(contexto, preguntas, device):
    rows = []
    chunks = preparar_chunks(contexto)
    store = VectorStoreManager(device=device)
    store.indexar_chunks(chunks)
    for model_name in MODELOS_QA:
        try:
            engine = QAEngine(model_name=model_name, device=device)
            for question in preguntas:
                started = time.perf_counter()
                retrieved, retrieval_scores = store.buscar(question, top_k=2)
                answer, qa_score = engine.extraer_respuesta_robusta(question, retrieved)
                rows.append({
                    "Modelo": model_name,
                    "Pregunta": question,
                    "Respuesta": answer,
                    "Score QA": qa_score,
                    "Similitud Coseno": float(retrieval_scores[0]),
                    "Tiempo (ms)": (time.perf_counter() - started) * 1000,
                    "Estado": "OK",
                })
        except Exception as error:
            rows.append({"Modelo": model_name, "Estado": f"ERROR: {error}"})
    return pd.DataFrame(rows)


def generar_graficos(df_resultados, df_modelos, df_overlap, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df_resultados, x="Score QA", y="Pregunta", color="#176b87")
    plt.title("Confianza QA por pregunta")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(output_dir / "scores_qa.png", dpi=200)
    plt.close()


def guardar_estadisticas_pdf(registros, pdf_path, results_dir, graphics_dir):
    """Guarda las consultas realizadas sobre un PDF y sus gráficos."""
    if not registros:
        print("No se realizaron consultas; no se generaron estadísticas del PDF.")
        return

    df = pd.DataFrame(registros)
    stem = Path(pdf_path).stem
    csv_path = results_dir / f"consultas_{stem}.csv"
    df.to_csv(csv_path, index=False)

    graphics_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 5))
    plt.bar(range(1, len(df) + 1), df["Score QA"], color="#176b87")
    plt.ylim(0, 1)
    plt.xlabel("Consulta")
    plt.ylabel("Score QA")
    plt.title(f"Score QA por consulta: {Path(pdf_path).name}")
    plt.tight_layout()
    plt.savefig(graphics_dir / f"scores_{stem}.png", dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.bar(range(1, len(df) + 1), df["Tiempo (ms)"], color="#3a7d44")
    plt.xlabel("Consulta")
    plt.ylabel("Tiempo (ms)")
    plt.title(f"Tiempo por consulta: {Path(pdf_path).name}")
    plt.tight_layout()
    plt.savefig(graphics_dir / f"tiempos_{stem}.png", dpi=200)
    plt.close()

    summary = pd.DataFrame([{
        "PDF": str(pdf_path),
        "Consultas": len(df),
        "Score promedio": df["Score QA"].mean(),
        "Tiempo promedio (ms)": df["Tiempo (ms)"].mean(),
        "Fragmentos promedio": df["Fragmentos recuperados"].mean(),
    }])
    summary.to_csv(results_dir / f"resumen_{stem}.csv", index=False)
    print(f"Estadísticas guardadas en {csv_path} y {graphics_dir}.")


def consultar_pdf(pdf_path, question, chunks, metadata, store, engine, device, top_k=2):
    """Responde una consulta usando un índice PDF ya construido."""
    started = time.perf_counter()
    retrieved, retrieval_scores = store.buscar(question, top_k=top_k)
    answer, qa_score = engine.extraer_respuesta_robusta(question, retrieved)
    retrieved_pages = []
    for chunk in retrieved:
        chunk_index = chunks.index(chunk)
        page = metadata[chunk_index]["pagina"]
        if page not in retrieved_pages:
            retrieved_pages.append(page)
    elapsed = (time.perf_counter() - started) * 1000
    record = {
        "PDF": str(pdf_path),
        "Pregunta": question,
        "Respuesta": answer,
        "Score QA": qa_score,
        "Similitud Coseno": float(retrieval_scores[0]) if len(retrieval_scores) else 0.0,
        "Fragmentos recuperados": len(retrieved),
        "Paginas recuperadas": ", ".join(map(str, retrieved_pages)),
        "Tiempo (ms)": elapsed,
        "Top-k": top_k,
    }
    print(f"\nPregunta: {question}\nRespuesta: {answer}")
    print(f"Score QA: {qa_score:.4f} | similitud: {record['Similitud Coseno']:.4f} | tiempo: {elapsed:.2f} ms")
    print(f"Fragmentos: {len(retrieved)} | paginas: {record['Paginas recuperadas']}")
    return record

    valid_models = df_modelos[df_modelos["Estado"] == "OK"] if not df_modelos.empty else df_modelos
    if not valid_models.empty:
        for value, title, filename, color in [
            ("Score QA", "Comparacion de score entre modelos", "comparacion_scores_modelos.png", "#e07a5f"),
            ("Tiempo (ms)", "Comparacion de tiempo entre modelos", "comparacion_tiempos_modelos.png", "#3a7d44"),
        ]:
            plt.figure(figsize=(9, 5))
            sns.barplot(data=valid_models, x="Modelo", y=value, color=color)
            plt.xticks(rotation=20, ha="right")
            plt.title(title)
            plt.tight_layout()
            plt.savefig(output_dir / filename, dpi=200)
            plt.close()

    plt.figure(figsize=(8, 5))
    sns.barplot(data=df_overlap, x="Overlap", y="Score QA", hue="Chunk size", palette="Set2")
    plt.title("Efecto del overlap en la confianza")
    plt.tight_layout()
    plt.savefig(output_dir / "comparacion_overlap.png", dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Laboratorio de QA extractivo y RAG con FAISS")
    parser.add_argument("--pdf", type=Path, help="PDF externo que se desea indexar")
    parser.add_argument("--question", help="Pregunta para el PDF externo")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_dir = Path("results")
    graphics_dir = results_dir / "graficos"
    results_dir.mkdir(exist_ok=True)

    if args.pdf:
        chunks, metadata, pages = cargar_pdf_como_chunks(args.pdf)
        print(f"PDF: {args.pdf} | paginas: {pages} | fragmentos: {len(chunks)}")
        if pages < 5:
            print("Advertencia: la rubrica solicita un documento individual de al menos cinco paginas.")
        store = VectorStoreManager(device=device)
        store.indexar_chunks(chunks)
        engine = QAEngine(device=device)
        registros = []
        if args.question:
            registros.append(consultar_pdf(args.pdf, args.question, chunks, metadata, store, engine, device))
        else:
            print("Escriba preguntas sobre el PDF. Use 'salir' para terminar y guardar las estadísticas.")
            while True:
                try:
                    question = input("\nPregunta sobre el PDF: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nEntrada finalizada.")
                    break
                if question.lower() in {"salir", "exit", "quit", "q"}:
                    break
                if not question:
                    print("La pregunta no puede estar vacía.")
                    continue
                registros.append(consultar_pdf(args.pdf, question, chunks, metadata, store, engine, device))
        guardar_estadisticas_pdf(registros, args.pdf, results_dir, graphics_dir)
        return

    engine = QAEngine(device=device)
    df_results = evaluar_preguntas(CONTEXTO_UES, PREGUNTAS_UES, device, engine=engine)
    df_results.to_csv(results_dir / "resultados_qa.csv", index=False)
    df_models = comparar_modelos(CONTEXTO_UES, PREGUNTAS_UES[:5], device)
    df_models.to_csv(results_dir / "comparacion_modelos.csv", index=False)
    overlap_rows = []
    for overlap in (0, 50, 100):
        result = evaluar_preguntas(CONTEXTO_UES, PREGUNTAS_UES[:5], device, overlap=overlap, engine=engine)
        overlap_rows.append({
            "Overlap": overlap,
            "Chunk size": 300,
            "Fragmentos": len(preparar_chunks(CONTEXTO_UES, 300, overlap)),
            "Score QA": result["Score QA"].mean(),
            "Tiempo (ms)": result["Tiempo (ms)"].mean(),
        })
    df_overlap = pd.DataFrame(overlap_rows)
    df_overlap.to_csv(results_dir / "comparacion_overlap.csv", index=False)
    generar_graficos(df_results, df_models, df_overlap, graphics_dir)
    print(df_results.to_string(index=False))
    print("Resultados y graficos generados en results/ y graficos/.")


if __name__ == "__main__":
    main()
