# Image légère : uniquement l'API et le modèle exporté
FROM python:3.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Dépendances d'abord (couche mise en cache tant que requirements-api.txt ne change pas)
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# 2. Seulement le code de l'API et le modèle exporté
COPY src/__init__.py src/app.py src/
COPY model/model.joblib model/model_info.json model/

# Utilisateur non root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
