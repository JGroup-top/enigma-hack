FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine.py distributed.py remote_worker.py build_corpus.py evaluate_corpus.py dot_model.py train_experiment.py train_experiment_v2.py train_generations.py seeds.json seeds_extra.json seeds_contrast.json ./
ENV DB_PATH=/data/enigma.sqlite3 ENGINE_HOST=0.0.0.0 ENGINE_PORT=8081 ENGINE_INTERVAL_SECONDS=120 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EXPOSE 8081
CMD ["python", "engine.py", "serve"]
