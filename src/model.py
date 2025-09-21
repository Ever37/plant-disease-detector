import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm # Para ver el progreso del entrenamiento

def build_model(num_classes):
    """
    Construye la arquitectura del modelo EfficientNetB0 con transfer learning.

    Args:
        num_classes (int): Número de clases de salida para la capa final.

    Returns:
        torch.nn.Module: El modelo listo para ser entrenado.
    """
    # Cargar el modelo pre-entrenado
    model = models.efficientnet_b0(weights='DEFAULT')

    # Congelar los parámetros del modelo base
    for param in model.parameters():
        param.requires_grad = False

    # Modificar la capa de clasificación final
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model

def train_model(model, train_loader, val_loader, epochs=20, lr=0.001):
    """
    Entrena el modelo usando los datos de entrenamiento y validación.

    Args:
        model (torch.nn.Module): El modelo a entrenar.
        train_loader (torch.utils.data.DataLoader): Datos de entrenamiento.
        val_loader (torch.utils.data.DataLoader): Datos de validación.
        epochs (int): Número de épocas de entrenamiento.
        lr (float): Tasa de aprendizaje.

    Returns:
        torch.nn.Module: El modelo entrenado.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} (Train)"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Evaluación en el conjunto de validación
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_accuracy = 100 * correct / total
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f} - Val Accuracy: {val_accuracy:.2f}%")

    return model

def evaluate_model(model, test_loader, class_names):
    """
    Evalúa el rendimiento del modelo en el conjunto de prueba.

    Args:
        model (torch.nn.Module): El modelo a evaluar.
        test_loader (torch.utils.data.DataLoader): Datos de prueba.
        class_names (list): Nombres de las clases.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    accuracy = np.mean(np.array(y_true) == np.array(y_pred)) * 100
    report = classification_report(y_true, y_pred, target_names=class_names)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\nAccuracy final en el conjunto de prueba: {accuracy:.2f}%")
    print("\nReporte de Clasificación:\n", report)
    print("\nMatriz de Confusión:\n", cm)

def save_model(model, path):
    """
    Guarda los parámetros (state_dict) de un modelo en un archivo.

    Args:
        model (torch.nn.Module): El modelo a guardar.
        path (str): La ruta donde se guardará el modelo.
    """
    torch.save(model.state_dict(), path)
    print(f"\nModelo guardado en: {path}")