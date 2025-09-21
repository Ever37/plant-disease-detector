# 🌿 Sistema de Detección de Enfermedades en Cultivos

Este proyecto implementa un sistema de **visión por computadora** basado
en **deep learning** y **transfer learning** para diagnosticar
enfermedades en hojas de plantas a partir de imágenes.\
El modelo fue entrenado con el dataset **PlantVillage**, alcanzando una
alta precisión en la identificación de **enfermedades** y
estados saludables.

------------------------------------------------------------------------

## 🚀 Características Principales

-   **🔎 Detección de enfermedades**: Identifica enfermedades y estados
    saludables en múltiples especies de plantas.
-   **⚡ Transfer Learning**: Utiliza la arquitectura **EfficientNetB0**
    pre-entrenada para un entrenamiento rápido y eficiente.
-   **🌐 API REST**: Servidor backend en **FastAPI**, ideal para
    integración con aplicaciones web o móviles.
-   **📊 Métricas de Evaluación**: Accuracy, Precision, Recall y Matriz
    de Confusión incluidas en el proceso de validación.

------------------------------------------------------------------------

## 🛠️ Requisitos del Sistema

-   Python **3.8 o superior**
-   Pip (gestor de paquetes de Python)
-   Una cuenta en [Kaggle](https://www.kaggle.com/) para descargar el
    dataset

------------------------------------------------------------------------

## ⚙️ Guía de Instalación y Ejecución

### 1️⃣ Clonar el Repositorio

``` bash
git clone https://github.com/Ever37/plant-disease-detector.git
cd plant-disease-detector
```

### 2️⃣ Configuración del Entorno Virtual

``` bash
python -m venv venv
```

Activación del entorno virtual:

-   macOS / Linux:

    ``` bash
    source venv/bin/activate
    ```

-   Windows:

    ``` bash
    venv\Scripts\activate
    ```

### 3️⃣ Instalación de Dependencias

``` bash
pip install -r requirements.txt
```

> 💡 Si aún no tienes el archivo `requirements.txt`, puedes generarlo
> con:

``` bash
pip freeze > requirements.txt
```

### 4️⃣ Preparación de los Datos

1.  Descarga el dataset **PlantVillage** desde Kaggle.\
2.  Coloca el archivo `plantdisease.zip` en la carpeta `data/raw`.\
3.  El script `main.py` se encargará de extraer y dividir los datos en
    **train, val y test**.

### 5️⃣ Entrenamiento del Modelo

Ejecuta el script principal:

``` bash
python main.py
```

Al finalizar, se generará el archivo del modelo en la carpeta `models`:

    models/modelo_enfermedades_v1.pth

### 6️⃣ Ejecución del Servidor API

``` bash
uvicorn api:app --reload
```

Servidor disponible en:

👉 <http://127.0.0.1:8000>

### 7️⃣ Documentación y Pruebas de la API

-   Documentación interactiva (Swagger UI):\
    👉 <http://127.0.0.1:8000/docs>

-   Endpoint de diagnóstico (`/diagnose`) para subir imágenes y obtener
    resultados.

------------------------------------------------------------------------

## 📂 Estructura del Proyecto

    ├── api.py                  # Definición de la API con FastAPI
    ├── main.py                 # Script principal (entrenamiento y evaluación)
    ├── models/                 # Modelos entrenados (.pth)
    ├── data/                   # Datos en crudo y procesados
    │   ├── raw/                # Dataset original (plantdisease.zip)
    │   ├── processed/          # Datos preparados (train/val/test)
    ├── requirements.txt        # Dependencias del proyecto
    └── README.md               # Documentación del proyecto

------------------------------------------------------------------------

## 📈 Resultados

Durante el entrenamiento, el modelo alcanzó métricas sobresalientes:

-   **Accuracy**: \> 95%\
-   **Precision**: Alta por clase\
-   **Recall**: Consistente en distintas especies\
-   **Matriz de Confusión**: Disponible para análisis detallado

------------------------------------------------------------------------

## 🤝 Contribuciones

¡Las contribuciones son bienvenidas! 🎉\
Puedes abrir un **issue** o enviar un **pull request** para mejorar el
proyecto.

------------------------------------------------------------------------