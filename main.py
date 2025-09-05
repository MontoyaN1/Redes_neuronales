# app_corregida_final.py
import streamlit as st
import tensorflow as tf
import numpy as np
from streamlit_drawable_canvas import st_canvas
import cv2

# Configuración
st.set_page_config(page_title="Reconocimiento de Números", layout="wide")
st.title("🎨 Reconocimiento de Números - Dibuja con el Mouse")


@st.cache_resource
def cargar_modelo():
    return tf.keras.models.load_model("modelo_mnist_entrenado.h5")


modelo = cargar_modelo()

# Canvas
col1, col2 = st.columns(2)

with col1:
    st.header("🎨 Dibuja un número")

    canvas_result = st_canvas(
        stroke_width=15,
        stroke_color="#FFFFFF",  # Trazo BLANCO
        background_color="#000000",  # Fondo NEGRO
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas",
        display_toolbar=True,
    )

    predecir_btn = st.button("🔍 Predecir Número", use_container_width=True)
    if st.button("🔄 Limpiar", use_container_width=True):
        st.rerun()

with col2:
    st.header("📊 Resultados")

    if predecir_btn and canvas_result.image_data is not None:
        try:
            # DEBUG: Mostrar imagen original del canvas
            st.write("**Imagen original del canvas:**")
            st.image(canvas_result.image_data, caption="Canvas original", width=200)

            # 1. Convertir canvas a array numpy
            canvas_array = np.array(canvas_result.image_data)

            # 2. Extraer solo el canal alpha (donde está el dibujo) o usar el canal rojo
            # El canvas devuelve RGBA, el dibujo está en los canales RGB (blanco)
            if canvas_array.shape[2] == 4:  # Si tiene canal alpha
                # Usar el canal rojo (donde está el trazo blanco)
                drawn_image = canvas_array[:, :, 0]  # Canal rojo
            else:
                drawn_image = np.mean(canvas_array[:, :, :3], axis=2)  # Promedio RGB

            # DEBUG: Mostrar imagen extraída
            st.write("**Canal extraído:**")
            st.image(drawn_image, caption="Canal extraído", width=200)

            # 3. INVERTIR: El modelo espera fondo negro y trazo blanco
            # Pero nuestro canvas ya tiene fondo negro y trazo blanco → PERFECTO
            # Solo necesitamos asegurar que el trazo sea blanco (255) y fondo negro (0)
            processed_image = drawn_image

            # 4. Umbralizar para asegurar blanco y negro puro
            _, binary_image = cv2.threshold(
                processed_image.astype(np.uint8), 127, 255, cv2.THRESH_BINARY
            )

            # DEBUG: Mostrar imagen binarizada
            st.write("**Imagen binarizada:**")
            st.image(binary_image, caption="Binaria", width=200)

            # 5. Encontrar el bounding box del dígito
            non_zero = cv2.findNonZero(binary_image)
            if non_zero is not None:
                x, y, w, h = cv2.boundingRect(non_zero)

                # Recortar el dígito
                cropped = binary_image[y : y + h, x : x + w]

                # Calcular el tamaño para redimensionar manteniendo aspect ratio
                max_dim = max(w, h)
                scale = 20.0 / max_dim  # Dejar margen en 28x28

                new_w = int(w * scale)
                new_h = int(h * scale)

                # Redimensionar
                resized = cv2.resize(cropped, (new_w, new_h))

                # Crear canvas 28x28 con fondo negro
                canvas_28 = np.zeros((28, 28), dtype=np.uint8)

                # Centrar el dígito redimensionado
                x_offset = (28 - new_w) // 2
                y_offset = (28 - new_h) // 2

                canvas_28[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = (
                    resized
                )
            else:
                # Si no se encuentra ningún trazo, usar imagen completa
                canvas_28 = cv2.resize(binary_image, (28, 28))

            # DEBUG: Mostrar imagen final
            st.write("**Imagen final (28x28):**")
            st.image(canvas_28, caption="Final para modelo", width=200)

            # 6. Normalizar como MNIST (0-1)
            img_processed = canvas_28.reshape(1, 28, 28, 1).astype("float32") / 255.0

            # 7. Predicción
            predictions = modelo.predict(img_processed, verbose=0)
            predicted_class = np.argmax(predictions)
            confidence = np.max(predictions)

            # 8. Resultados
            st.success(f"**🎯 Predicción: Número {predicted_class}**")
            st.metric("Confianza", f"{confidence:.2%}")

            # 9. Todas las probabilidades
            st.subheader("Probabilidades:")
            for i, prob in enumerate(predictions[0]):
                if prob > 0.01:  # Mostrar solo > 1%
                    st.write(f"Número {i}: {prob:.2%}")

        except Exception as e:
            st.error(f"Error: {str(e)}")
            import traceback

            st.text(traceback.format_exc())
    elif predecir_btn:
        st.warning("⚠️ Por favor, dibuja un número primero")

# Información adicional para debug
with st.expander("🔍 Debug Info"):
    if predecir_btn and canvas_result.image_data is not None:
        st.write("**Forma del array del canvas:**", canvas_result.image_data.shape)
        st.write("**Valores únicos:**", np.unique(canvas_result.image_data))
        st.write(
            "**Rango de valores:**",
            np.min(canvas_result.image_data),
            "a",
            np.max(canvas_result.image_data),
        )
