# Actividad Formativa: GitHub Copilot - Sistema de Recomendación

**Estudiante:** Emmanuel Toro Valladares 
**Institución:** INACAP  
**Repositorio:** `AI_project`  

## Descripción del proyecto

Este repositorio contiene el desarrollo de la actividad formativa orientada a explorar el uso de **GitHub Copilot** como herramienta de asistencia en inteligencia artificial. A partir de instrucciones en lenguaje natural dentro de Visual Studio Code, se generó un sistema básico de recomendación de productos en Python utilizando el algoritmo **K-Nearest Neighbors (KNN)** (`scikit-learn`), junto con `pandas` y `numpy`.

---

## Proceso de desarrollo paso a paso

### 1. Configuración de GitHub y GitHub Copilot
Se ingresó a GitHub, se gestionó el acceso a **GitHub Copilot** y se creó el repositorio `AI_project` inicializado con su archivo `README.md`.

![Creación del repositorio en GitHub](img/repositorio.png)

### 2. Clonación del repositorio en Visual Studio Code
Se abrió Visual Studio Code y se clonó el repositorio de forma local mediante la terminal integrada utilizando `git clone`.

![Repositorio clonado en VS Code](img/vsc_archivo.png)

### 3. Generación del código inicial (`recommendation_system.py`)
Se creó el archivo `recommendation_system.py` y se utilizó el chat de **GitHub Copilot** para generar la estructura base del modelo:
- Carga del conjunto de datos desde `products.csv` con `pandas`.
- Selección de las características (`feature1`, `feature2`, `feature3`) y la etiqueta (`label`).
- División de los datos en entrenamiento (80%) y prueba (20%) mediante `train_test_split`.
- Entrenamiento del clasificador `KNeighborsClassifier(n_neighbors=5)` y cálculo de precisión (`accuracy_score`).
- Definición de la función `recommend(product_features)` para predecir la categoría de un nuevo producto.

![Generación de código con GitHub Copilot](img/chat_copilot.png)

### 4. Generación del dataset de prueba (`products.csv`) y ejecución
Con ayuda de GitHub Copilot se generó el archivo `products.csv` con 30 registros de ejemplo distribuidos en tres categorías (`Electronics`, `Home` y `Sports`). Posteriormente, se ejecutó `recommendation_system.py` verificando un **100% de accuracy** en la evaluación y obteniendo la recomendación `Electronics` para el producto de ejemplo `[1.0, 2.0, 3.0]`.

![Ejecución del modelo en terminal](img/chat_copilot2.png.png)

### 5. Control de versiones y subida a GitHub
Finalmente, se registraron los cambios locales y se subieron al repositorio remoto mediante los comandos:

![Comandos en terminal](img/terminal.png)

```bash
git add .
git commit -m "Add recommendation system example"
git push -u origin main