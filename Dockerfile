FROM python:3.11-slim

WORKDIR /srv/acsonus/src/backend/advisor

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PORT=5050 \
    PYTHONUNBUFFERED=1

EXPOSE 5050

CMD ["python", "app.py"]
