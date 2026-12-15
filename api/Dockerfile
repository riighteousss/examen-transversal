FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Genera y coloca localmente ambos artefactos desde datos autorizados antes de construir.
COPY main.py modelo_cnn.keras clases.json ./
ENV PORT=8000
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT}
