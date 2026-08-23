# Datos

`documento_fuente.pdf` es el documento extenso utilizado para las pruebas de chunking, overlap, embeddings, FAISS y QA sobre documentos largos.

Para realizar varias consultas de forma interactiva, ejecute desde la carpeta raíz del proyecto:

```powershell
.\venv\Scripts\python.exe main.py --pdf .\data\documento_fuente.pdf
```

Escriba una pregunta por línea y use `salir`, `exit`, `quit` o `q` para finalizar. Al terminar se guardan las estadísticas en `results/consultas_documento_fuente.csv` y `results/resumen_documento_fuente.csv`, junto con los gráficos en `results/graficos/`.

Para consultar otro PDF, reemplace la ruta del archivo después de `--pdf`.
