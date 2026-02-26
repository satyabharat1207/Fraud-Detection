# Base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements First
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy rest of project
COPY . .

# Expose ports for FastApi and Streamlit
EXPOSE 8080
EXPOSE 8501

# Run FastApi
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
