import os
import shutil
import glob
import zipfile
from sklearn.model_selection import train_test_split
import torch
from torchvision import datasets, transforms
import random

def prepare_data_and_create_dataloaders(raw_data_zip_path, base_dir, train_dir, val_dir, test_dir, batch_size=32):
    """
    Maneja la preparación de datos: extrae el archivo zip, divide los datos en train/val/test,
    y crea los DataLoaders de PyTorch.

    Args:
        raw_data_zip_path (str): Ruta al archivo zip con los datos sin procesar.
        base_dir (str): Directorio raíz donde están las carpetas de clases después de la extracción.
        train_dir (str): Directorio de destino para los datos de entrenamiento.
        val_dir (str): Directorio de destino para los datos de validación.
        test_dir (str): Directorio de destino para los datos de prueba.
        batch_size (int): Tamaño del lote para los DataLoaders.

    Returns:
        tuple: (train_loader, val_loader, test_loader, class_names).
    """
    print("--- 1. Extrayendo y dividiendo datos ---")
    
    # 1. Extraer el archivo zip en el directorio de datos
    extraction_dir = os.path.join(os.path.dirname(os.path.dirname(raw_data_zip_path)), 'extracted')
    if not os.path.exists(extraction_dir):
        os.makedirs(extraction_dir)
        with zipfile.ZipFile(raw_data_zip_path, 'r') as zip_ref:
            zip_ref.extractall(extraction_dir)

    # 2. Encontrar la ruta correcta a las imágenes (plantvillage/PlantVillage)
    # y dividir los datos en train/val/test si no existen
    if not os.path.exists(train_dir) or not os.path.exists(val_dir) or not os.path.exists(test_dir):
        print("Realizando división de datos (70/20/10)...")
        # Eliminar directorios de splits si ya existen y crearlos de nuevo
        for d in [train_dir, val_dir, test_dir]:
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d)

        class_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        for class_folder in class_folders:
            class_path = os.path.join(base_dir, class_folder)
            all_images = glob.glob(os.path.join(class_path, '*.JPG'))
            all_images.extend(glob.glob(os.path.join(class_path, '*.jpg')))

            if len(all_images) > 0:
                train_images, temp_images = train_test_split(all_images, test_size=0.3, random_state=42)
                val_images, test_images = train_test_split(temp_images, test_size=0.333, random_state=42)

                os.makedirs(os.path.join(train_dir, class_folder), exist_ok=True)
                os.makedirs(os.path.join(val_dir, class_folder), exist_ok=True)
                os.makedirs(os.path.join(test_dir, class_folder), exist_ok=True)

                for img in train_images: shutil.move(img, os.path.join(train_dir, class_folder))
                for img in val_images: shutil.move(img, os.path.join(val_dir, class_folder))
                for img in test_images: shutil.move(img, os.path.join(test_dir, class_folder))

    # 3. Crear los DataLoaders
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(30),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_test_transforms)
    test_dataset = datasets.ImageFolder(test_dir, transform=val_test_transforms)
    
    class_names = train_dataset.classes
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, class_names