FROM python:3.11-slim
WORKDIR /app
COPY model/serve-requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY model /app/model
ENV PYTHONPATH=/app/model
ENV FCT_CHECKPOINT=/app/model/checkpoints/fct-chat.pt
EXPOSE 8000
CMD ["uvicorn", "serve:app", "--app-dir", "/app/model", "--host", "0.0.0.0", "--port", "8000"]
