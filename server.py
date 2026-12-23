
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from pathlib import Path
from datetime import datetime
from PIL import Image
from io import BytesIO
from inference import analyze_image

app = FastAPI()

SAVE_DIR = Path("received_images")
SAVE_DIR.mkdir(exist_ok=True)


@app.get("/", response_class=HTMLResponse)
async def home():
    return """
    <html>
        <head>
            <meta name="viewport"
                  content="width=device-width, initial-scale=1">
            <title>SmartGlasses Camera</title>
        </head>
        <body>
            <h1>SmartGlasses Camera</h1>

            <form action="/upload"
                  method="post"
                  enctype="multipart/form-data">

                <input type="file"
                       name="file"
                       accept="image/*"
                       capture="environment"
                       required>

                <br><br>

                <button type="submit">
                    Send Image
                </button>
            </form>
        </body>
    </html>
    """



@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):

    image_data = await file.read()

    try:
        image = Image.open(BytesIO(image_data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Invalid image")

    filename = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    ) + ".jpg"

    save_path = SAVE_DIR / filename

    image.save(save_path)

    print("\nImage received successfully!")
    print("Resolution:", image.size)
    print("Size:", round(len(image_data) / 1024, 2), "KB")

    # AI inference
    response, latency = analyze_image(image)

    print("AI Response:", response)
    print(f"Processing latency: {latency:.3f} s")

    return {
        "status": "success",
        "filename": filename,
        "resolution": image.size,
        "received_size_kb": round(len(image_data) / 1024, 2),
        "ai_response": response,
        "processing_latency_s": round(latency, 3)
    }

