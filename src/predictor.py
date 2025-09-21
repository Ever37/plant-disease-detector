import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import numpy as np

def diagnose_image(image_path, model_path, class_names):
    """
    Diagnostica si una imagen está sana o enferma.

    Args:
        image_path (str): Ruta de la imagen a diagnosticar.
        model_path (str): Ruta del modelo PyTorch entrenado.
        class_names (list): Lista de nombres de las clases.

    Returns:
        tuple: Un string ('Enferma' o 'Sana'), la confianza y la clasificación original.
    """
    # 1. Cargar el modelo entrenado
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(class_names)

    # Crear la arquitectura del modelo
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    # Cargar los pesos guardados
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Error: No se encontró el archivo del modelo en {model_path}")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval() # Poner el modelo en modo de evaluación

    # 2. Preparar la imagen de entrada
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    image_tensor = preprocess(image).unsqueeze(0).to(device)

    # 3. Realizar la predicción
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)

    top_prob, top_class_idx = torch.max(probabilities, 1)
    predicted_class = class_names[top_class_idx.item()]
    confidence = top_prob.item() * 100

    # 4. Lógica de clasificación binaria (Sana vs. Enferma)
    # Lista de nombres de clases que indican que la planta está sana
    # Debes ajustar esta lista según tu dataset.
    healthy_classes = [name for name in class_names if 'healthy' in name.lower()]

    if predicted_class in healthy_classes:
        diagnosis = "Sana"
    else:
        diagnosis = "Enferma"

    return diagnosis, confidence, predicted_class