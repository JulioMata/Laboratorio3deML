# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from src.chunking import extraer_oracion_relevante

class QAEngine:
    def __init__(self, model_name="mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es", device="cpu"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def extraer_respuesta_robusta(self, pregunta, retrieved_chunks, min_score=0.001):
        """Busca la respuesta dentro de los chunks usando el modelo QA o fallback por oraciones."""
        if not retrieved_chunks:
            return "NO ENCONTRADA", 0.0

        mejor_respuesta = "NO ENCONTRADA"
        mejor_score = 0.0
        chunk_mas_relevante = retrieved_chunks[0]

        for chunk in retrieved_chunks:
            inputs = self.tokenizer(
                pregunta,
                chunk,
                return_tensors="pt",
                max_length=384,
                truncation=True,
                stride=96,
                return_overflowing_tokens=True,
            )
            model_inputs = {key: value.to(self.device) for key, value in inputs.items() if key in {"input_ids", "attention_mask", "token_type_ids"}}
            with torch.no_grad():
                outputs = self.model(**model_inputs)

            for window in range(outputs.start_logits.shape[0]):
                start_logits = outputs.start_logits[window].clone()
                end_logits = outputs.end_logits[window].clone()

                # Penalizar token [CLS]
                start_logits[0] = -10000.0
                end_logits[0] = -10000.0

                start_idx = torch.argmax(start_logits).item()
                end_idx = torch.argmax(end_logits).item()

                score_val = (torch.softmax(start_logits, dim=-1)[start_idx] * torch.softmax(end_logits, dim=-1)[end_idx]).item()

                if end_idx >= start_idx and (end_idx - start_idx) < 35 and score_val > mejor_score:
                    tokens = model_inputs["input_ids"][window][start_idx : end_idx + 1]
                    candidate = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                    if len(candidate) > 2:
                        mejor_respuesta = candidate
                        mejor_score = score_val
                        chunk_mas_relevante = chunk

        # Fallback si no hay span claro
        if mejor_respuesta == "NO ENCONTRADA" or mejor_score < min_score:
            mejor_respuesta = extraer_oracion_relevante(pregunta, chunk_mas_relevante)
            mejor_score = min_score

        return mejor_respuesta, round(mejor_score, 4)