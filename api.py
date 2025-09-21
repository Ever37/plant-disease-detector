# api.py

import io
import os
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import numpy as np

# --- 1. Cargar el modelo al inicio de la API ---
# Esta es la parte crucial para el rendimiento.
app = FastAPI()

# Definir la lista de clases y la ruta del modelo
# Asegúrate de que esta lista coincida con tu entrenamiento
class_names = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 'Potato___Early_blight', 
    'Potato___Late_blight', 'Potato___healthy', 'Tomato_Bacterial_spot', 
    'Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_Leaf_Mold', 
    'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites_Two_spotted_spider_mite', 
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus', 
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy'
]
MODEL_PATH = './models/modelo_enfermedades_v1.pth'

# Cargar el modelo una sola vez al iniciar la API
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes = len(class_names)

model = models.efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, num_classes)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# Preprocesamiento de la imagen de entrada
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.get("/")
def read_root():
    return {"message": "API de Detección de Enfermedades de Plantas"}

@app.post("/diagnose")
async def diagnose_image_api(file: UploadFile = File(...)):
    """
    Endpoint que diagnostica una imagen subida.
    """
    # 1. Leer la imagen y convertirla a bytes
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # 2. Preprocesar la imagen
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    # 3. Realizar la predicción
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    
    # 4. Decodificar el resultado
    top_prob, top_class_idx = torch.max(probabilities, 1)
    predicted_class = class_names[top_class_idx.item()]
    confidence = top_prob.item() * 100
    
    # Lógica de clasificación binaria
    healthy_classes = [name for name in class_names if 'healthy' in name.lower()]
    diagnosis = "Sana" if predicted_class in healthy_classes else "Enferma"

    # 5. Devolver la respuesta
    return JSONResponse(content={
        "diagnosis": diagnosis,
        "confidence": round(confidence, 2),
        "predicted_class": predicted_class
    })