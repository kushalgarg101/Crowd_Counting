from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from uuid import uuid4
from PIL import Image
import io
from typing import cast
import os

from inference import model_inference

app = FastAPI()
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
full_uploads_path = UPLOAD_DIR.resolve()

# Max upload size 10MB
MAX_UPLOAD = 10 * 1024 * 1024

@app.post("/upload/")
async def upload_image(file: UploadFile = File(...)):
    if not (file.content_type and file.content_type.startswith("image/")):
        raise HTTPException(status_code=400, detail="Only image uploads are allowed.")

    #read into memory
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="No content.")
    if len(contents) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail=f"Image too large. Max {MAX_UPLOAD} bytes.")

    #validate
    try:
        img = Image.open(io.BytesIO(contents))
        img.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

    #save
    safe_name = cast(str, file.filename)
    dest = UPLOAD_DIR / safe_name
    with open(dest, "wb") as f:
        f.write(contents)

    upload_path = os.path.join(UPLOAD_DIR, file.filename)  #type:ignore
    print(upload_path)
    output = model_inference(upload_path)
    return FileResponse(output, media_type="image/png")
