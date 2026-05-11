import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

carpeta = "graficas_renales"

if not os.path.exists(carpeta):
    os.makedirs(carpeta)

df = pd.read_csv("renalbreath_100.csv")

X = df.drop("renal", axis=1)
y = df["renal"]

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = Sequential()

model.add(Dense(16, activation='relu', input_shape=(X_train.shape[1],)))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.2
)

loss, accuracy = model.evaluate(X_test, y_test)

print(f"Accuracy: {accuracy * 100:.2f}%")

plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'], label='Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Validación')
plt.title('Accuracy del Modelo')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()

plt.savefig(f"{carpeta}/accuracy.png")
plt.close()

plt.figure(figsize=(8,5))
plt.plot(history.history['loss'], label='Entrenamiento')
plt.plot(history.history['val_loss'], label='Validación')
plt.title('Loss del Modelo')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid()

plt.savefig(f"{carpeta}/loss.png")
plt.close()

y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred_classes)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("Matriz de Confusión")

plt.savefig(f"{carpeta}/matriz_confusion.png")
plt.close()

fpr, tpr, thresholds = roc_curve(y_test, y_pred)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,5))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
plt.plot([0,1],[0,1],'--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Curva ROC')
plt.legend()
plt.grid()

plt.savefig(f"{carpeta}/roc.png")
plt.close()

plt.figure(figsize=(8,5))
plt.hist(df['creatinina'], bins=15)
plt.title('Distribución Creatinina')
plt.xlabel('Creatinina')
plt.ylabel('Frecuencia')
plt.grid()

plt.savefig(f"{carpeta}/creatinina.png")
plt.close()

plt.figure(figsize=(8,5))
plt.hist(df['urea'], bins=15)
plt.title('Distribución Urea')
plt.xlabel('Urea')
plt.ylabel('Frecuencia')
plt.grid()

plt.savefig(f"{carpeta}/urea.png")
plt.close()

plt.figure(figsize=(10,5))

plt.plot(y_test.values[:20], label='Real', marker='o')
plt.plot(y_pred_classes[:20], label='Predicción IA', marker='x')

plt.title('Comparación Real vs IA')
plt.xlabel('Muestras')
plt.ylabel('Clase')
plt.legend()
plt.grid()

plt.savefig(f"{carpeta}/predicciones.png")
plt.close()

print("Gráficas guardadas correctamente en la carpeta:", carpeta)