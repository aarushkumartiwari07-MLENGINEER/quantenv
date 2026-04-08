# Final Production-Grade Dockerfile for QuantEnv
FROM python:3.11-slim

# Set environment variables for clean performance
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set the working directory
WORKDIR /app

# Copy the entire project (respecting .dockerignore)
COPY . .

# Install dependencies (Strict, stable versions from requirements.txt)
RUN pip install --no-cache-dir -r requirements.txt

# Run the simulation using the inference layer (required for hackathon)
CMD ["python", "inference.py"]
