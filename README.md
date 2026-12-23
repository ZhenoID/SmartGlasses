# SmartGlasses — Local Vision-Language Processing

## Project Overview

This project implements a preliminary smart glasses prototype that enables wireless image transmission and local vision-language processing.

Camera images are transmitted over Wi-Fi to a laptop, where a lightweight Vision-Language Model (VLM) processes the received images and generates textual descriptions.

## System Architecture

ESP32-S3-CAM → Wi-Fi → FastAPI Server → Local SmolVLM → Text Response

## Hardware Environment

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 5600H |
| GPU | NVIDIA GeForce GTX 1650 |
| GPU Memory | 4 GB |
| RAM | 16 GB DDR4 |
| Operating System | Windows 10 |
| Target Camera Module | ESP32-S3-CAM with OV5640 |

## Software Environment

- Python 3.10
- PyTorch 2.11.0
- CUDA Runtime 12.8
- Hugging Face Transformers 4.51.3
- FastAPI
- Uvicorn
- Pillow

## AI Model

HuggingFaceTB/SmolVLM-256M-Instruct


## Project Structure

- server.py — HTTP server, image reception, decoding and storage.
- inference.py — Model initialization, preprocessing and text generation.
- requirements.txt — Python dependencies.

## Running the Server

```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Connect both devices to the same  Wi-Fi network.

Open local IP address with port 8000 in the smartphone browser.

Send an image the server.

The server returns a JSON response containing:

- Image filename
- Image resolution
- Received file size
- AI-generated description
- Model processing latency