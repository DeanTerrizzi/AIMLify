# The churn-prediction service: docker build -t churn-service . && docker run -p 8000:8000 churn-service
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV MODEL_PATH=results/model.json PROFILE_PATH=results/reference_profile.json
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
