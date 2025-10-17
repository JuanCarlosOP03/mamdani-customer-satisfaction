# 🧠 Sistema Difuso de Mamdani — Evaluación de la Satisfacción del Cliente

Este proyecto implementa un **Sistema Difuso de Mamdani** desarrollado en Python para evaluar el **nivel de satisfacción del cliente**, utilizando el enfoque clásico de inferencia difusa.

---

## 📋 Descripción general

El sistema analiza dos variables de entrada (inputs) para determinar un valor de salida (output) que representa la satisfacción general del cliente.

### 🔹 Variables de entrada

1. **Tiempo de espera (0–90 min)**
   Representa el tiempo que un cliente espera antes de recibir atención.

   * 0 → Atención inmediata.
   * 90 → Tiempo máximo observado.

2. **Calidad del servicio (0–10)**
   Evalúa la percepción del cliente sobre la atención recibida.

   * 0 → Servicio muy malo.
   * 10 → Servicio excelente.

### 🔸 Variable de salida

**Nivel de satisfacción del cliente (0–10)**
Clasificada cualitativamente como:

* Muy insatisfecho
* Insatisfecho
* Neutral
* Satisfecho
* Muy satisfecho

El sistema utiliza **funciones de pertenencia triangulares y trapezoidales** y un conjunto de **nueve reglas difusas tipo Mamdani**.

---

## ⚙️ Estructura del sistema difuso

```text
Entrada (crisp)
     ↓
Fuzzificación
     ↓
Inferencia (reglas)
     ↓
Agregación
     ↓
Defuzzificación
     ↓
Salida (crisp)
```

El valor de salida (crisp) representa la satisfacción global en una escala numérica de 0 a 10, que posteriormente se traduce en una etiqueta cualitativa.

---

## 🚀 Ejecución

### 🧩 Requisitos

Asegúrate de tener instaladas las siguientes librerías:

```bash
pip install requirements.txt
```

### ▶️ Ejecución del script

Ejecuta el archivo desde la terminal:

```bash
python main.py
```

### 💬 Entradas dinámicas

El programa solicitará las entradas directamente al usuario:

```bash
Ingrese la calidad del servicio (0–10): 7
Ingrese el tiempo de espera (0–90 minutos): 20
```

### 📊 Salida esperada

```text
=========================================================
🔹 Evaluación del Sistema Difuso
=========================================================
Calidad del servicio: 7.0
Tiempo de espera: 20.0
---------------------------------------------------------
Nivel de satisfacción (crisp): 7.52 - (Satisfecho)
---------------------------------------------------------
Categorías más probables: Satisfecho: 0.85, Neutral: 0.15
=========================================================
```

---

## 🧠 Conceptos clave

* **Crisp:** valor numérico resultante de la defuzzificación que resume la satisfacción global.
* **Inferencia difusa:** proceso que aplica reglas del tipo “SI… ENTONCES…” para combinar entradas y producir una conclusión.
* **Defuzzificación:** convierte los valores difusos en un resultado numérico interpretable.

---

## 📂 Estructura del proyecto

```
SistemasDifusos/
│
├── main.py              # Script principal del sistema difuso
├── requirements.txt    # Dependencias del entorno
└── README.me           # Documentación del proyecto
```


