# Sistema de Question Answering (QA) y RAG sobre la Universidad de El Salvador (UES)

**Asignatura:** Laboratorio de Machine Learning / NLP  
**Institución:** Universidad de El Salvador (UES)  
**Enlace al Notebook:** [`LaboratorioML.ipynb`](./LaboratorioML.ipynb)

---

## 1. Descripción del Proyecto
Este proyecto implementa y evalúa diferentes arquitecturas de **Question Answering (QA)** y **Retrieval-Augmented Generation (RAG)** extractivas. El objetivo es responder preguntas sobre la historia e institucionalidad de la UES utilizando modelos de embeddings densos (*SentenceTransformers*), indexación vectorial con **FAISS**, y modelos *Encoder* basados en BERT finetuneados para QA en español.

---

## 2. Estructura del Repositorio
```text
LaboratorioML/
│
├── README.md                  # Documentación principal del proyecto
├── LaboratorioML.ipynb        # Notebook completamente ejecutado
├── requirements.txt           # Dependencias del entorno Python
│
├── data/                      # Documentos de contexto y PDFs
│   └── documento_fuente.pdf   # Documento extenso UES (>= 5 páginas)
│
├── src/                       # Módulos de código reutilizable
│   └── funciones_qa.py        # Funciones del pipeline Retriever + Reader
│
├── results/                   # Tablas de resultados en formato CSV
│   ├── resultados_qa.csv
│   └── comparacion_modelos.csv
│
├── graficos/                  # Gráficos generados de latencias y scores
│
└── docs/                      # Documentación y memoria final
    └── informe.pdf            # Informe técnico 
    