# views.py
import os
import io
import torch
import pandas as pd
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from django.core.files.storage import default_storage
import re

# ----------------------------
# Global model & tokenizer
# ----------------------------
MODEL_NAME = "google/flan-t5-small"  # Lightweight instruction-tuned LLM
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"  # avoid MPS issues
device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

# Store latest uploaded dataset globally
global_df = None

# ----------------------------
# CSV Upload & Clean API
# ----------------------------
class UploadCSVView(APIView):
    """
    Upload a CSV file; clean and store it for subsequent queries.
    """
    def post(self, request):
        global global_df
        try:
            file = request.FILES.get("file")
            if not file:
                return Response({"error": "No CSV uploaded"}, status=400)

            path = default_storage.save(file.name, file)
            df = pd.read_csv(default_storage.path(path))

            # Clean dataset
            df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_')
            df = df.drop_duplicates()

            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].fillna("unknown").astype(str).str.strip()
                else:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].mean())

            global_df = df  # store for AskModelView

            csv_buf = io.StringIO()
            df.to_csv(csv_buf, index=False)
            csv_buf.seek(0)

            return Response({
                "message": "CSV uploaded and cleaned successfully.",
                "cleaned_csv": csv_buf.getvalue()
            })
        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


# ----------------------------
# AskModelView API
# ----------------------------
class AskModelView(APIView):
    """
    Answer numeric/statistical queries using Pandas and textual queries using Flan-T5.
    """
    def post(self, request):
        global global_df
        if global_df is None:
            return Response({"error": "No dataset uploaded yet"}, status=400)

        question = request.data.get("query", "")
        if not question:
            return Response({"error": "Please provide a query"}, status=400)

        try:
            df = global_df

            # ----- Numeric/statistical query detection -----
            numeric_patterns = [
                r'average|mean', r'sum|total', r'max|highest|largest', r'min|lowest|smallest',
                r'count|number of'
            ]
            numeric_detected = any(re.search(pat, question, re.IGNORECASE) for pat in numeric_patterns)

            if numeric_detected:
                # Try to extract numeric column name
                col_candidates = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
                col_found = None
                for col in col_candidates:
                    if re.search(col, question, re.IGNORECASE):
                        col_found = col
                        break

                if col_found:
                    # Handle common aggregates
                    if re.search(r'average|mean', question, re.IGNORECASE):
                        result = df[col_found].mean()
                    elif re.search(r'sum|total', question, re.IGNORECASE):
                        result = df[col_found].sum()
                    elif re.search(r'max|highest|largest', question, re.IGNORECASE):
                        max_val = df[col_found].max()
                        row = df[df[col_found] == max_val].iloc[0].to_dict()
                        result = row
                    elif re.search(r'min|lowest|smallest', question, re.IGNORECASE):
                        min_val = df[col_found].min()
                        row = df[df[col_found] == min_val].iloc[0].to_dict()
                        result = row
                    elif re.search(r'count|number of', question, re.IGNORECASE):
                        result = len(df)
                    else:
                        result = f"Could not determine aggregate for column {col_found}"
                else:
                    result = "No numeric column matched your query."

                return Response({"response": result})

            # ----- Textual query: use Flan-T5 -----
            # Provide a summarized context (first 50 rows)
            context_rows = df.head(50).astype(str).to_dict(orient="records")
            context_text = " | ".join([", ".join([f"{k}: {v}" for k, v in row.items()]) for row in context_rows])

            prompt = f"Answer the question based on the dataset: {context_text} Question: {question}"

            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=1024
            ).to(device)

            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                num_beams=4,
                early_stopping=True
            )

            answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

            if not answer.strip():
                answer = "No answer could be generated. Try a more specific question."

            return Response({"response": answer})

        except Exception as e:
            return Response({"error": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
