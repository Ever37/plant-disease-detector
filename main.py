# main.py

import os
import shutil
import glob
import random
from src.data_loader import prepare_data_and_create_dataloaders
from src.model import build_model, train_model, evaluate_model, save_model

def main():
    """
    Función principal que orquesta el flujo de trabajo de entrenamiento y evaluación del modelo.
    """
    # Establecer la ruta base del proyecto
    project_base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_base_dir, 'data')
    models_dir = os.path.join(project_base_dir, 'models')

    # Definir las rutas de los splits
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')
    
    # Rutas para el dataset
    raw_data_zip_path = os.path.join(data_dir, 'raw', 'plantdisease.zip')
    base_dir = os.path.join(data_dir, 'extracted', 'plantvillage', 'PlantVillage')

    # 1. Cargar y preparar los datos
    print("--- Etapa 1: Preparación de Datos ---")
    
    # Se encarga de extraer, dividir y crear los DataLoaders
    train_loader, val_loader, test_loader, class_names = prepare_data_and_create_dataloaders(
        raw_data_zip_path=raw_data_zip_path,
        base_dir=base_dir,
        train_dir=train_dir,
        val_dir=val_dir,
        test_dir=test_dir
    )
    print("\nDataLoaders creados con éxito.")

    # 2. Construcción y Entrenamiento del Modelo
    print("\n--- Etapa 2: Entrenamiento del Modelo ---")
    num_classes = len(class_names)
    model = build_model(num_classes)
    trained_model = train_model(model, train_loader, val_loader)
    
    # 3. Evaluación y Persistencia del Modelo
    print("\n--- Etapa 3: Evaluación y Guardado ---")
    evaluate_model(trained_model, test_loader, class_names)
    
    model_path = os.path.join(models_dir, 'modelo_enfermedades_v1.pth')
    save_model(trained_model, model_path)
    
    print("\nProceso de entrenamiento y evaluación completado. El modelo está listo para la API. ✅")

if __name__ == "__main__":
    main()