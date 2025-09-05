import tensorflow as tf
from tensorflow.keras.datasets import mnist  # type: ignore
import numpy as np
from tensorflow.keras.utils import to_categorical  # type: ignore
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
import numpy as np


(X_entrenamiento, Y_entrenamiento), (X_pruebas, Y_pruebas) = mnist.load_data()

X_entrenamiento = X_entrenamiento.reshape(X_entrenamiento.shape[0], 28, 28, 1)
X_pruebas = X_pruebas.reshape(X_pruebas.shape[0], 28, 28, 1)

Y_entrenamiento = to_categorical(Y_entrenamiento)
Y_pruebas = to_categorical(Y_pruebas)


X_entrenamiento = X_entrenamiento.astype("float32") / 255
X_pruebas = X_pruebas.astype("float32") / 255

filas = 2
columnas = 8
num = filas * columnas
imagenes = X_entrenamiento[0:num]
etiquetas = Y_entrenamiento[0:num]
fig, axes = plt.subplots(filas, columnas, figsize=(1.5 * columnas, 2 * filas))
for i in range(num):
    ax = axes[i // columnas, i % columnas]
    ax.imshow(imagenes[i].reshape(28, 28), cmap="gray_r")
    ax.set_title("Label: {}".format(np.argmax(etiquetas[i])))
plt.tight_layout()
plt.show()


rango_rotacion = 30
mov_ancho = 0.25
mov_alto = 0.25

rango_acercamiento = [0.5, 1.5]

datagen = ImageDataGenerator(
    rotation_range=rango_rotacion,
    width_shift_range=mov_ancho,
    height_shift_range=mov_alto,
    zoom_range=rango_acercamiento,
)

datagen.fit(X_entrenamiento)

filas = 4
columnas = 8
num = filas * columnas
print("ANTES:\n")
fig1, axes1 = plt.subplots(filas, columnas, figsize=(1.5 * columnas, 2 * filas))
for i in range(num):
    ax = axes1[i // columnas, i % columnas]
    ax.imshow(X_entrenamiento[i].reshape(28, 28), cmap="gray_r")
    ax.set_title("Label: {}".format(np.argmax(Y_entrenamiento[i])))
plt.tight_layout()
plt.show()
print("DESPUES:\n")
fig2, axes2 = plt.subplots(filas, columnas, figsize=(1.5 * columnas, 2 * filas))
for X, Y in datagen.flow(
    X_entrenamiento,
    Y_entrenamiento.reshape(Y_entrenamiento.shape[0], 10),
    batch_size=num,
    shuffle=False,
):
    for i in range(0, num):
        ax = axes2[i // columnas, i % columnas]
        ax.imshow(X[i].reshape(28, 28), cmap="gray_r")
        ax.set_title("Label: {}".format(int(np.argmax(Y[i]))))
    break
plt.tight_layout()
plt.show()


modelo = tf.keras.models.Sequential(
    [
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ]
)


modelo.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])


data_gen_entrenamiento = datagen.flow(X_entrenamiento, Y_entrenamiento, batch_size=32)


TAMANO_LOTE = 32


print("Entrenando modelo...")
epocas = 60
history = modelo.fit(
    data_gen_entrenamiento,
    epochs=epocas,
    batch_size=TAMANO_LOTE,
    validation_data=(X_pruebas, Y_pruebas),
    steps_per_epoch=int(np.ceil(60000 / float(TAMANO_LOTE))),
    validation_steps=int(np.ceil(10000 / float(TAMANO_LOTE))),
)

print("Modelo entrenado!")

print("Guardando modelo...")
modelo.save("modelo_mnist_entrenado.h5")
print("✅ Modelo guardado como 'modelo_mnist_entrenado.h5'")
