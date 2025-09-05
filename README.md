# Redes Neuronales
Pruebas con redes neuronales aplicado a la ciberseguridad. Por el momento se usan redes convulucionales para predecir números del 1 al 9.


## Instalación y ejecución


Clona el repositorio:

```bash
git clone https://github.com/MontoyaN1/Redes_neuronales.git
```

Se requiere de Python 3.11 o una versión inferior. Descargalo [aquí](https://www.python.org/downloads/)


Accede al proyecto con:


```bash
cd Redes_neuronales
```

Y ahora hay que crear un entorno virtual de Python para contener las dependencias:

```bash 

python -m venv .venv

#O

python3 -m venv .venv

```

Ahora hay que activarlo


### Linux/Unix

```bash

source .venv/bin/activate


```


### Windows/DOS

```powershell

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

.\.venv\Scripts\Activate
```


Una vez dentro del entornor virtual instalamos las dependencias con `pip`:

```bash
pip install -r requeriments.txt
```


Ahora ejecutamos con `streamlit` para la parte visual:


```bash
streamlit run main.py
```


## Carpetas y código


El proyecto consta de un archivo `main.py` donde contiene lo que va renderizar streamlit y consumiendo el modelo del archivo `modelo_mnist_entrenado.h5`. Que fue generado usando el código en `modelo.py` donde se entrena el modelo con números de la biblioteca `mnist` que contiene más de 70000 números del 1 al 9 escritos a mano en una resolución de 28x28

De dichos datos se entrena el modelo con 60000 y se valida o prueba con 10000. Además se rotan las imágenes para hacer más robusto al modelo

## Librerías y dependencias

Para la parte visual se usa `streamlit` y para el modelo `tensorflow`. Además de dependencias como `numpy` y `matplotlib` para el tema de trabajar con los datos y hacer ajustes, y se usa `streamlit_drawable_canvas` y `opencv-python` para el tema de permitir al usuario escribir con el mouse como si fuera a mano y transformar eso a una imágene en una resolución de 28 x 28 para que el modelo pueda predecir el número escrito
