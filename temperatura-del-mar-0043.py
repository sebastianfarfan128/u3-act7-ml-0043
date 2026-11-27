# Sebastian Farfan NC = 0043
# =====================================================
# Predicción de TEMPERATURA DEL MAR a partir del MES DEL AÑO
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Nombres de los meses para mostrar en consola y gráfica
nombres_meses = [
    'Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun',
    'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic'
]

# 2️⃣ CREAR LOS DATOS (primeros 9 meses del año: Enero a Septiembre)
np.random.seed(7)
meses = np.arange(1, 10).reshape(-1, 1)  # meses 1 a 9

# Temperatura superficial del mar (°C): empieza en ~19°C en enero y sube ~1.1°C por mes + ruido
temperaturas_mar = 19 + 1.1 * meses.flatten() + np.random.normal(0, 0.6, 9)

datos = pd.DataFrame({
    'Mes': meses.flatten(),
    'Nombre_Mes': nombres_meses[:9],
    'Temperatura_Mar_C': temperaturas_mar
})

print("📊 Primeros 5 meses registrados:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (mes del año), y = salida (temperatura del mar)
X = datos[['Mes']]
y = datos['Temperatura_Mar_C']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Temp_Mar = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Mes")

# 7️⃣ PREDECIR LOS MESES RESTANTES DEL AÑO (Octubre a Diciembre: meses 10 al 12)
meses_futuros = np.arange(10, 13).reshape(-1, 1)
temps_futuras = modelo.predict(meses_futuros)

print("\n🔮 Predicción de temperatura del mar para el último trimestre:")
for m, t in zip(meses_futuros.flatten(), temps_futuras):
    print(f"   Mes {m:2d} ({nombres_meses[m-1]}) → {t:.2f} °C")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos (Ene - Sep)
sns.scatterplot(x=X_train['Mes'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento (Ene - Sep)')
sns.scatterplot(x=X_test['Mes'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = np.arange(1, 10).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura (Oct - Dic, zona punteada)
plt.plot(meses_futuros, temps_futuras, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción (Oct - Dic)')

# Etiquetas de los 12 meses en el eje X
plt.xticks(ticks=range(1, 13), labels=nombres_meses)

plt.title('🌊 Predicción de Temperatura del Mar según el Mes del Año', fontsize=14, fontweight='bold')
plt.xlabel('Mes del año')
plt.ylabel('Temperatura del mar (°C)')
plt.legend()
plt.tight_layout()
plt.show()
print("Hecho por Sebastian Farfan NC = 0043")