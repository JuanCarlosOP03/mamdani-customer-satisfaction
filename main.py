"""
====================================================
Sistema Difuso de Mamdani para Evaluar la Satisfacción del Cliente
====================================================

Este script implementa un **Sistema Difuso de Mamdani** para evaluar el nivel de
**satisfacción del cliente**, utilizando el enfoque clásico de inferencia difusa.

El sistema se estructura bajo las siguientes etapas del proceso de inferencia:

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

📊 **Descripción general:**
El objetivo es determinar el nivel de satisfacción de un cliente con base en
dos variables de entrada:

1. **Tiempo de espera:**  
   Representa el tiempo que el cliente debe aguardar para recibir atención.  
   Se considera un rango entre 0 y 90 minutos, donde:
   - 0 minutos → atención inmediata.  
   - 90 minutos → tiempo máximo observado históricamente.

2. **Calidad del servicio:**  
   Se obtiene a través de una encuesta al finalizar la experiencia.  
   Escala de 0 a 10:
   - 0 → servicio muy malo.  
   - 10 → servicio excelente.

📈 **Variable de salida:**  
El resultado del sistema es la **satisfacción del cliente**, expresada en una escala cualitativa:
- Muy insatisfecho  
- Insatisfecho  
- Neutral  
- Satisfecho  
- Muy satisfecho

El sistema utiliza funciones de pertenencia triangulares y trapezoidales
para modelar las variables y aplicar reglas difusas tipo Mamdani.
Finalmente, el proceso de defuzzificación entrega un valor numérico (crisp)
que representa el nivel de satisfacción global del cliente.

"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl



def main(
    service_quality_value: int,
    waiting_time_value: int
):
    """
    ====================================================
    Evaluación Difusa del Nivel de Satisfacción del Cliente
    ====================================================

    Esta función implementa un **Sistema Difuso de Mamdani**
    que evalúa el nivel de **satisfacción del cliente**
    en función de dos variables de entrada:

    - **Calidad del servicio (0 a 10):**
      Representa la percepción del cliente sobre la atención recibida.
      Un valor de 0 indica un servicio muy malo y 10 indica un servicio excelente.

    - **Tiempo de espera (0 a 90 minutos):**
      Representa el tiempo que el cliente debió esperar para recibir atención.
      Un tiempo mayor tiende a reducir la satisfacción.

    El sistema aplica las etapas clásicas de inferencia difusa:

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

    Las funciones de pertenencia utilizadas son de tipo triangular y trapezoidal.
    Se definen nueve reglas difusas que modelan la relación entre las variables
    de entrada y la satisfacción percibida por el cliente.

    El resultado final es un valor **crisp** que representa el grado numérico
    de satisfacción global.

    Args:
        service_quality (int): Nivel de calidad del servicio (0–10).
        waiting_time (int): Tiempo de espera en minutos (0–90).

    Returns:
        None
            La función muestra en consola (o mediante logger) los valores de entrada
            y el nivel de satisfacción resultante del sistema difuso.

    Ejemplo:
        >>> main(service_quality=7, waiting_time=20)
        ======================================
        🔹 Evaluación del Sistema Difuso
        ======================================
        Calidad del servicio: 7
        Tiempo de espera: 20
        --------------------------------------
        Nivel de satisfacción (crisp): 8.42
        ======================================

    """
    # Variable de entrada 1: Calidad del servicio (0 a 10)
    service_quality = ctrl.Antecedent(
        universe=np.arange(
            start=0, 
            stop=11, 
            step=1
        ), 
        label='service_quality'
    )

    # Variable de entrada 2: Tiempo de espera (0 a 90)
    waiting_time = ctrl.Antecedent(
        universe=np.arange(
            start=0, 
            stop=90, 
            step=1
        ), 
        label='waiting_time'
    )

    # Variable de salida: Nivel de satisfacción (0 a 10)
    satisfaction = ctrl.Consequent(
        universe=np.arange(
            start=0, 
            stop=11, 
            step=1
        ), 
        label='satisfaction'
    )

    # ==========================
    # Funciones de pertenencia
    # ==========================


    # Calidad del servicio
    service_quality['bad']              = fuzz.trimf(x=service_quality.universe, abc=[0, 0, 4])
    service_quality['average']          = fuzz.trimf(x=service_quality.universe, abc=[2, 5, 8])
    service_quality['good']             = fuzz.trimf(service_quality.universe, abc=[6, 10, 10])

    # Tiempo de espera
    waiting_time['short']               = fuzz.trapmf(x=waiting_time.universe, abcd=[0, 0, 10, 30])
    waiting_time['medium']              = fuzz.trimf(x=waiting_time.universe, abc=[20, 45, 70])
    waiting_time['long']                = fuzz.trapmf(x=waiting_time.universe, abcd=[60, 75, 90, 90])

    # Satisfacción del cliente
    satisfaction['very_dissatisfied']   = fuzz.trimf(x=satisfaction.universe, abc=[0, 0, 2])
    satisfaction['dissatisfied']        = fuzz.trimf(x=satisfaction.universe, abc=[1, 3, 5])
    satisfaction['neutral']             = fuzz.trimf(x=satisfaction.universe, abc=[4, 5, 6])
    satisfaction['satisfied']           = fuzz.trimf(x=satisfaction.universe, abc=[5, 7, 9])
    satisfaction['very_satisfied']      = fuzz.trimf(x=satisfaction.universe, abc=[8, 10, 10])

    # --- Cada regla representa una combinación entre calidad del servicio y tiempo de espera

    # Mala Calidad 
    rule1 = ctrl.Rule(
        antecedent=service_quality['bad'] & waiting_time['long'], 
        consequent=satisfaction['very_dissatisfied']
    )

    rule2 = ctrl.Rule(
        antecedent=service_quality['bad'] & waiting_time['medium'], 
        consequent=satisfaction['dissatisfied']
    )

    rule3 = ctrl.Rule(
        antecedent=service_quality['bad'] & waiting_time['short'], 
        consequent=satisfaction['neutral']
    )

    # Calidad Media
    rule4 = ctrl.Rule(
        antecedent=service_quality['average'] & waiting_time['long'], 
        consequent=satisfaction['dissatisfied']
    )

    rule5 = ctrl.Rule(
        antecedent=service_quality['average'] & waiting_time['medium'], 
        consequent=satisfaction['neutral']
    )
    rule6 = ctrl.Rule(
        antecedent=service_quality['average'] & waiting_time['short'], 
        consequent=satisfaction['satisfied']
    )

    # Calidad buena
    rule7 = ctrl.Rule(
        antecedent=service_quality['good'] & waiting_time['long'],
        consequent=satisfaction['neutral']
    )

    rule8 = ctrl.Rule(
        antecedent=service_quality['good'] & waiting_time['medium'], 
        consequent=satisfaction['satisfied']
    )

    rule9 = ctrl.Rule(
        antecedent=service_quality['good'] & waiting_time['short'], 
        consequent=satisfaction['very_satisfied']
    )


    # ==========================
    # Creación del sistema difuso
    # ==========================

    satisfaction_ctrl = ctrl.ControlSystem(rules=[
        rule1, rule2, rule3,
        rule4, rule5, rule6,
        rule7, rule8, rule9
    ])

    satisfaction_sim = ctrl.ControlSystemSimulation(control_system=satisfaction_ctrl)

    # ==========================
    # Resultados
    # ==========================
    
    # Datos de entrada (puedes cambiarlos para probar distintos escenarios)
    satisfaction_sim.input['service_quality'] = service_quality_value
    satisfaction_sim.input['waiting_time'] = waiting_time_value

    # Procesamiento del sistema difuso
    satisfaction_sim.compute()

    # Obtención del crisp_value
    crisp_value = satisfaction_sim.output['satisfaction']
    
    # Determinación de los grados de pertenecia de cada conjunto
    mf_values = {
        'Muy insatisfecho': fuzz.interp_membership(x=satisfaction.universe, xmf=satisfaction['very_dissatisfied'].mf,   xx=crisp_value),
        'Insatisfecho':     fuzz.interp_membership(x=satisfaction.universe, xmf=satisfaction['dissatisfied'].mf,        xx=crisp_value),
        'Neutral':          fuzz.interp_membership(x=satisfaction.universe, xmf=satisfaction['neutral'].mf,             xx=crisp_value),
        'Satisfecho':       fuzz.interp_membership(x=satisfaction.universe, xmf=satisfaction['satisfied'].mf,           xx=crisp_value),
        'Muy satisfecho':   fuzz.interp_membership(x=satisfaction.universe, xmf=satisfaction['very_satisfied'].mf,      xx=crisp_value)
    }


    # Filtrado de las pertenencias
    mf_values_sorted = sorted(
        mf_values.items(), 
        key=lambda x: x[1], 
        reverse=True
    )
    
    mf_values_string = ', '.join(
        [
            "{}: {:.2f}".format(key, value) for key, value in mf_values_sorted if value > 0
        ]
    )
    
    # Obtención de las entradas
    inputs = satisfaction_sim.input._get_inputs()
    
    # Uso de el crisp_value ponderado para determinar nivel de satisfacción
    
    if crisp_value <= 2:
        label = "Muy insatisfecho"
    elif crisp_value <= 4:
        label = "Insatisfecho"
    elif crisp_value <= 6:
        label = "Neutral"
    elif crisp_value <= 8:
        label = "Satisfecho"
    else:
        label = "Muy satisfecho"
        
    
    # Impresión de resultados
    message = """
    =========================================================
    🔹 Evaluación del Sistema Difuso
    =========================================================
    Calidad del servicio: {}
    Tiempo de espera: {}
    ---------------------------------------------------------
    Nivel de satisfacción (crisp): {:.2f} - ({})
    ---------------------------------------------------------
    Categorías más probables: {}
    =========================================================

    """
    
    print(
        message.format(
            inputs['service_quality'],
            inputs['waiting_time'],
            crisp_value,
            label,
            mf_values_string
        )
    )
    
    
if __name__ == "__main__":
    
    service_quality_value = float(input("Ingrese la calidad del servicio (0–10): "))
    waiting_time_value = float(input("Ingrese el tiempo de espera (0–90 minutos): "))

    # Validación de rangos
    if not (0 <= service_quality_value <= 10):
        raise ValueError("La calidad del servicio debe estar entre 0 y 10.")
    if not (0 <= waiting_time_value <= 90):
        raise ValueError("El tiempo de espera debe estar entre 0 y 90 minutos.")
    
    main(
        service_quality_value=service_quality_value,
        waiting_time_value=waiting_time_value
    )