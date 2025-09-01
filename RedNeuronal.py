import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt


#Red Neuronal que aprenda a convertir de celsius a fahrenheit

celsius = np.array([
    -40.0, -20.0, -10.0, 0.0, 5.5, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.5, 50.0, 60.0
], dtype=float)


fahrenheit = np.array([
    -40.0, -4.0, 14.0, 32.0, 41.9, 50.0, 59.0, 68.0, 77.0, 86.0, 95.0, 104.0, 114.9, 122.0, 140.0
], dtype=float)


#este es la red neuronal que solo tiene entrada y salida
#capa = tf.keras.layers.Dense(1, input_shape = [1]) #keras.layers.Dense hace que calcule multiplicación por un peso + un sesgo para que asi se pueda acercar al resultado

# Creamos el modelo
#modelo = tf.keras.Sequential([capa])

#y esto es la caapa en la esta aparte de las redes de entrada y salida, las capas ocultas
oculta1 = tf.keras.layers.Dense(units=3, input_shape=[1])
oculta2 = tf.keras.layers.Dense(units=3)
salida = tf.keras.layers.Dense(units=1)
modelo = tf.keras.Sequential([oculta1, oculta2,salida])


# Compilamos el modelo
modelo.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), #ajustar los pesos y minimiza el error
    loss='mean_squared_error' #el loss calcula la diferencia entre lo predicho y lo real para ajustar los pesos del modelo y mejorar la próxima prediccion
)

print("Aprendiendo...")
historial = modelo.fit(celsius, fahrenheit, epochs = 6000, verbose = False) #Aca estamos entrenando el modelo con los datos de celsius y fahrenheit
                                                                            #epochs es para las vueltas que va a dar en los datos para aprender
                                                                            #verbose = False es para no ver nada en pantalla mientras entrena.
print("Modelo Entrenado")

plt.plot(historial.history['loss'])
plt.title("Perdida durante el entrenamiento")
plt.xlabel("Epocas")
plt.ylabel("Loss")
plt.show()


valorCelsius = np.array([[float(input("Ingresa un valor en °C: "))]])
resultado = modelo.predict(valorCelsius)
print(f"{resultado[0][0]:.2f}")
