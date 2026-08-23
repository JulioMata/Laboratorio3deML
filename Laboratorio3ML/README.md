# Sistema de Question Answering (QA) y RAG sobre la Universidad de El Salvador (UES)
# Laboratorio ML: QA y RAG en espanol

## Información del Estudiante / Equipo
* **Nombre(s):** Julio Enrique De La Quadra Mata
* **Institución:** Universidad de El Salvador (UES)
* **Facultad:**  Facultad de Ingeniería y Arquitectura
* **Curso:** Cursos de Especialización de Machine Learning / Laboratorio de ML

---

## Objetivo del Proyecto
Diseñar, implementar y evaluar un sistema integral de **Question Answering (QA)** y **Retrieval-Augmented Generation (RAG)** basado en la arquitectura Transformer. El proyecto abarca desde pruebas extractivas básicas sobre contextos acotados hasta la indexación semántica de documentos extensos mediante embeddings y bases de datos vectoriales (**FAISS**).

## 1. Descripción del Proyecto
Este proyecto implementa y evalúa diferentes arquitecturas de **Question Answering (QA)** y **Retrieval-Augmented Generation (RAG)** extractivas. El objetivo es responder preguntas sobre la historia e institucionalidad de la UES utilizando modelos de embeddings densos (*SentenceTransformers*), indexación vectorial con **FAISS**, y modelos *Encoder* basados en BERT finetuneados para QA en español.


## Estructura
- `LaboratorioML.ipynb`: desarrollo teorico, experimentos y tablas.
- `main.py`: ejecucion reproducible y consulta de PDFs externos.
- `src/`: chunking, embeddings, QA y carga PDF.
- `results/`: resultados CSV.
- `results/graficos/`: comparaciones de scores, tiempos y overlap.
- `data/documento_fuente.pdf`: documento extenso utilizado en las pruebas.
- `docs/informe.pdf`: copia del informe técnico `Desafio 3.pdf`.
- `ConsidereacionesYRubrica.pdf`, `LaboratorioNo2.pdf`: instrucciones del laboratorio.

## Instalacion
Se recomienda Python 3.10 o superior y un entorno virtual:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Los pesos de Hugging Face se descargan automaticamente y no deben incluirse en el repositorio.

## Ejecucion
Para ejecutar las diez preguntas sobre el contexto de la UES, comparar los tres modelos y generar CSV/graficos:

```powershell
.\venv\Scripts\python.exe main.py
```

Para leer un PDF externo y responder varias preguntas de forma interactiva:

```powershell
.\venv\Scripts\python.exe main.py --pdf .\data\documento_fuente.pdf
```

Escriba una pregunta por línea. Use `salir`, `exit`, `quit` o `q` para terminar. Al salir se guardan el historial en `results/consultas_documento_fuente.csv`, el resumen en `results/resumen_documento_fuente.csv` y gráficos de score/tiempo en `results/graficos/`. Para ejecutar una única consulta sin modo interactivo puede usar `--question`.

El PDF usado para la evidencia de documentos extensos es `data/documento_fuente.pdf` y tiene al menos cinco paginas. El programa informa las paginas recuperadas y el numero de fragmentos.

## Modelos
- `PlanTL-GOB-ES/roberta-base-bne-sqac`
- `Recognai/bert-base-spanish-wwm-cased-xquad`
- `mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es`

## 2. Estructura del Repositorio
```text
LaboratorioML/
│
├── README.md                  # Documentación principal del proyecto
├── Lab3.ipynb                 # Notebook principal del laboratorio
├── requirements.txt           # Dependencias del entorno Python
│
├── data/                      # Documentos de contexto y PDFs
│   └── documento_fuente.pdf   # Documento extenso UES (>= 5 páginas)
│
├── src/                       # Módulos de código reutilizable
│   └── funciones_qa.py        # Funciones del pipeline Retriever + Reader
│
├── results/                   # Tablas CSV generadas al ejecutar el notebook
│
├── graficos/                  # Gráficos generados de latencias y scores
│
└── docs/                      # Documentación y memoria final
    └── informe.md             # Plantilla del informe técnico
```
## Resultados y analisis
La tabla principal contiene respuesta, score QA, similitud coseno, fragmentos recuperados, tiempo, tamano de chunk y overlap. Los CSV y graficos se guardan en `results/` y `results/graficos/`. La comparacion de modelos registra ventajas y limitaciones observables: score, latencia y disponibilidad. Un score alto no garantiza correccion cuando la respuesta no aparece en el contexto; por eso se conserva la prueba de preguntas sin respuesta y se marca la confianza minima.

## Limitaciones
QA extractivo solo puede seleccionar texto del contexto. La extraccion de PDFs escaneados requiere OCR, y los resultados dependen del idioma/calidad del documento, del modelo descargado y del dispositivo disponible.

## Entrega
El notebook debe ejecutarse desde el inicio para que las celdas de resultados, tablas y graficos queden guardadas junto con el analisis final. Complete el nombre del estudiante/equipo y el enlace de GitHub en la portada antes de entregar.
