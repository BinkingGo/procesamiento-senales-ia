import numpy as np
import tensorflow as tf
from scipy.io.wavfile import write

# --- 1. Generación de Datos Sintéticos ---
# Parámetros de la señal
sampling_rate = 16000  # Frecuencia de muestreo
duration = 1  # Duración en segundos
t = np.linspace(0., duration, sampling_rate, endpoint=False)
num_samples = len(t)

# Señal original (onda sinusoidal)
clean_signal = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)
clean_signal = clean_signal.astype(np.float32)

# Añadir ruido aleatorio
noise = np.random.normal(0, 0.1, num_samples).astype(np.float32)
noisy_signal = clean_signal + noise

# Preparar los datos para el entrenamiento
# Reshape a (num_samples, 1) para que el modelo lo acepte como entrada
x_data = noisy_signal.reshape(-1, 1)
y_data = clean_signal.reshape(-1, 1)

# --- 2. Construcción y Entrenamiento del Modelo ---
# Se utiliza una red neuronal densa simple
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(1,)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)
])

# Compilar el modelo con un optimizador y una función de pérdida
model.compile(optimizer='adam', loss='mean_squared_error')

# Entrenar el modelo
print("Entrenando el modelo...")
model.fit(x_data, y_data, epochs=20, batch_size=32, validation_split=0.2)
print("Entrenamiento finalizado.")

# --- 3. Predicción y Guardado de Archivos ---
# Usar el modelo entrenado para limpiar la señal ruidosa
predicted_signal = model.predict(x_data).flatten()

# Guardar las señales para poder escucharlas
write("clean_signal.wav", sampling_rate, (clean_signal * 32767).astype(np.int16))
write("noisy_signal.wav", sampling_rate, (noisy_signal * 32767).astype(np.int16))
write("denoised_signal.wav", sampling_rate, (predicted_signal * 32767).astype(np.int16))

print("Archivos de audio guardados: clean_signal.wav, noisy_signal.wav, denoised_signal.wav")