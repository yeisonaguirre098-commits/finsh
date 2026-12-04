# 1. Crear entorno virtual
py -3.11 -m venv venv

# 2. Activar entorno virtual
.\venv\Scripts\Activate.ps1

# 3. Actualizar herramientas de instalación
python -m pip install --upgrade pip setuptools wheel

# 4. Instalar DeepFace
python -m pip install deepface==0.0.105

# 5. Instalar OpenCV con soporte gráfico
python -m pip uninstall opencv-contrib-python-headless opencv-python-headless opencv-contrib-python opencv-python -y
python -m pip install opencv-python==4.11.0.86

# 6. Instalar NumPy
python -m pip install numpy

# 7. Verificar instalación
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import deepface; print('DeepFace instalado correctamente')"
python -c "import numpy; print('NumPy:', numpy.__version__)"

# 8. Verificar versión de OpenCV instalada
pip list | findstr opencv