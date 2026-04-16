from fastapi import FastAPI, UploadFile, File
import shutil
import os
from services.pdfparser import extract_text
from ai.graph import graph

app = FastAPI()

UPLOAD_DIR = "dataset"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/")
def home():
    return {"message": "AI running 🚀"}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text(file_path)

    result = graph.invoke({"text": text})

    return result["final_output"]