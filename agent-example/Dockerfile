FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py billing_rules.py classifier.py gigachat_client.py internet_demo.py context_routes.py ./
COPY ai_support ./ai_support
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
