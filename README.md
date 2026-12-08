# Calibración de redes neuronales

[Español](#español) · [English](#english)

---

## Español

### Qué problema resuelve

Una red bien **calibrada** produce probabilidades fiables: si predice una clase con un 80 % de confianza, debería acertar más o menos el 80 % de las veces. Las redes profundas suelen estar mal calibradas, normalmente por exceso de confianza, y eso es un problema cuando las probabilidades se usan para tomar decisiones.

El proyecto mide experimentalmente cómo afectan a la calibración varias técnicas habituales, usando el **ECE** (*Expected Calibration Error*), la NLL y los diagramas de fiabilidad:

- **Parte I:** aumento de datos y *Monte Carlo Dropout*, con distintos niveles de **desequilibrio de clases** simulado.
- **Parte II:** *Temperature Scaling* y *Focal Loss* (con distintos valores de γ).

### Datos

Ambos conjuntos se descargan automáticamente con `tf.keras.datasets`; no hay datos en el repositorio.

- **CIFAR-10** (Parte I, y experimento de ejemplo de la Parte II), convertido a escala de grises 32×32.
- **Fashion-MNIST** (estudios propios de la Parte II).

En la Parte I, el desequilibrio se simula eliminando un porcentaje de ejemplos de algunas clases del conjunto de entrenamiento. Validación (20 % de *train*) y test se mantienen equilibrados.

### Enfoque

Los notebooks parten de **plantillas proporcionadas por el profesorado** de la asignatura: carga de datos, modelos base, funciones de ECE y diagramas de fiabilidad, *Temperature Scaling* y *Focal Loss*. El trabajo propio está en las secciones **«Implementación del alumno»**: diseño de los estudios, escenarios de desequilibrio, configuraciones, selección por validación y análisis. Las memorias de `docs/` explican los resultados en detalle.

**Parte I** (`notebooks/01_calibration_augmentation_mc_dropout.ipynb`):

- *Estudio 1. Aumento de datos.* Sin aumento, aumento suave y aumento fuerte, en tres escenarios: sin desequilibrio, desequilibrio suave y desequilibrio severo. CNN de 356 234 parámetros, 20 épocas, `batch_size=128`.
- *Estudio 2. Monte Carlo Dropout.* Modelo base frente a MC Dropout con p = 0.2, 0.5 y 0.8 (dropout activo en inferencia y promedio de varias pasadas), en los mismos tres escenarios.
- En cada escenario se elige la configuración con menor ECE en **validación** y solo esa se evalúa en **test**.

**Parte II** (`notebooks/02_calibration_temperature_scaling_focal_loss.ipynb`):

- *Estudio 1. Temperature Scaling.* Se ajusta la temperatura `T` minimizando la NLL en validación y se aplica en test.
- *Estudio 2. Focal Loss.* Entrenamiento con γ ∈ {1, 2, 3, 4, 5} frente a *cross-entropy*, y combinación con *Temperature Scaling*.

### Resultados

Todos los valores están tomados de las salidas de los notebooks.

**Parte I. Estudio 1 (aumento de datos, CIFAR-10).** Configuración elegida por ECE en validación:

| Escenario | Configuración elegida | ECE test | Accuracy test |
|---|---|---:|---:|
| Sin desequilibrio | Aumento suave | 0.019 | 0.6317 |
| Desequilibrio suave | Aumento fuerte | 0.010 | 0.5349 |
| Desequilibrio severo | Aumento fuerte | 0.345 | 0.2929 |

**Parte I. Estudio 2 (MC Dropout, CIFAR-10).** Configuración elegida por ECE en validación:

| Escenario | Configuración elegida | ECE test | Accuracy test |
|---|---|---:|---:|
| Sin desequilibrio | Base | 0.015 | 0.3788 |
| Desequilibrio suave | Base | 0.009 | 0.3723 |
| Desequilibrio severo | MC Dropout 0.8 | 0.222 | 0.1158 |

**Parte II (Fashion-MNIST, test).**

| Modelo | Calibración | Accuracy | NLL | ECE | T |
|---|---|---:|---:|---:|---:|
| Cross-entropy | Sin TS | 0.8911 | 0.3294 | 0.0316 | — |
| Cross-entropy | Con TS | 0.8911 | 0.3106 | **0.0056** | 1.332 |
| Focal γ=1 | Sin TS | 0.8897 | 0.3142 | 0.0065 | — |
| Focal γ=1 | Con TS | 0.8897 | 0.3143 | **0.0045** | 0.986 |
| Focal γ=2 | Sin TS | 0.8845 | 0.3407 | 0.0403 | — |
| Focal γ=3 | Sin TS | 0.8851 | 0.3593 | 0.0768 | — |
| Focal γ=4 | Sin TS | 0.8796 | 0.3967 | 0.1056 | — |
| Focal γ=5 | Sin TS | 0.8818 | 0.4222 | 0.1323 | — |

Conclusiones:

- *Temperature Scaling* reduce el ECE de *cross-entropy* de 0.032 a 0.006 sin cambiar la *accuracy*, porque solo reescala los *logits*.
- *Focal Loss* con γ=1 ya sale casi calibrada (T ≈ 1). Con γ más altos el modelo se vuelve **infra-confiado** y el ECE empeora de forma monótona.
- Con desequilibrio severo ninguna técnica de la Parte I consigue una buena calibración ni una buena *accuracy*. En los escenarios moderados, el aumento de datos mejora la calibración a costa de *accuracy*.

### Estructura

```
notebooks/
  01_calibration_augmentation_mc_dropout.ipynb
  02_calibration_temperature_scaling_focal_loss.ipynb
docs/
  report_part1_es.pdf      # memoria de la Parte I (español)
  report_part2_es.pdf      # memoria de la Parte II (español)
requirements.txt
```

### Cómo reproducirlo

Requisitos: Python 3.12. Se recomienda GPU (los notebooks se ejecutaron en Google Colab). La Parte I entrena muchos modelos y en CPU tarda horas.

```bash
git clone https://github.com/lvs42/neural-network-calibration.git
cd neural-network-calibration
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook notebooks/
```

- La primera celda de código de cada notebook contiene `!pip install -q scikeras tensorflow …`, pensada para Colab. Si ya has instalado `requirements.txt`, quita esa línea para no cambiar la versión de TensorFlow. `scikeras` no se usa.
- También se puede abrir directamente en Colab: *File → Open notebook → GitHub*.

### Limitaciones

- Una sola ejecución por configuración, sin repeticiones con distintas semillas: no hay intervalos de confianza. Al re-ejecutar la Parte II en CPU con las versiones de `requirements.txt`, las métricas cambian poco (ECE de *cross-entropy* 0.033 → 0.005 con TS) y las conclusiones se mantienen.
- Modelos pequeños sobre CIFAR-10 en escala de grises: la *accuracy* absoluta es baja (≈ 0.12–0.73) y las conclusiones son sobre calibración relativa, no sobre rendimiento.
- En la Parte I, cada escenario se ejecuta en una celda que reutiliza variables globales de celdas anteriores. Hay que ejecutar el notebook en orden.
- Los ejemplos de la plantilla del profesorado (CIFAR-10, Parte II) se mantienen como referencia, pero no forman parte de los estudios propios.

### Autoría

**Lucila Vázquez Soriano**. Entregas del tema 9 (Calibración) de la asignatura *Machine Learning* del Máster Universitario en Ciencia de Datos (Universidad de Alicante), 2026. Las plantillas de partida son del profesorado de la asignatura.

### Licencia

Código bajo licencia [MIT](LICENSE). Las plantillas de partida proporcionadas por el profesorado de la asignatura pertenecen a sus autores.

---

## English

### Problem

A well-**calibrated** network outputs reliable probabilities: if it predicts a class with 80% confidence, it should be right about 80% of the time. Deep networks are often miscalibrated, usually overconfident, which is a problem whenever the probabilities feed into decisions.

This project measures experimentally how several common techniques affect calibration, using **ECE** (Expected Calibration Error), NLL and reliability diagrams:

- **Part I:** data augmentation and Monte Carlo Dropout, under different levels of simulated **class imbalance**.
- **Part II:** Temperature Scaling and Focal Loss (with several values of γ).

### Data

Both datasets are downloaded automatically with `tf.keras.datasets`; no data is stored in the repository.

- **CIFAR-10** (Part I, and the template example in Part II), converted to 32×32 grayscale.
- **Fashion-MNIST** (the author's own studies in Part II).

In Part I, imbalance is simulated by removing a percentage of the training examples of some classes. Validation (20% of train) and test stay balanced.

### Approach

The notebooks start from **templates provided by the course instructors**: data loading, base models, ECE and reliability-diagram helpers, Temperature Scaling and Focal Loss. The author's own work is in the **"Implementación del alumno"** (student implementation) sections: study design, imbalance scenarios, configurations, validation-based selection and analysis. The reports in `docs/` (in Spanish) discuss the results in detail.

**Part I** (`notebooks/01_calibration_augmentation_mc_dropout.ipynb`):

- *Study 1. Data augmentation.* No augmentation, mild augmentation and strong augmentation, in three scenarios: balanced, mild imbalance and severe imbalance. A 356,234-parameter CNN, 20 epochs, `batch_size=128`.
- *Study 2. Monte Carlo Dropout.* The base model vs MC Dropout with p = 0.2, 0.5 and 0.8 (dropout active at inference, averaging several passes), in the same three scenarios.
- In each scenario, the configuration with the lowest **validation** ECE is selected, and only that one is evaluated on **test**.

**Part II** (`notebooks/02_calibration_temperature_scaling_focal_loss.ipynb`):

- *Study 1. Temperature Scaling.* The temperature `T` is fitted by minimizing NLL on validation and then applied to test.
- *Study 2. Focal Loss.* Training with γ ∈ {1, 2, 3, 4, 5} vs cross-entropy, and in combination with Temperature Scaling.

### Results

All values are taken from the notebook outputs.

**Part I. Study 1 (data augmentation, CIFAR-10).** Configuration selected by validation ECE:

| Scenario | Selected configuration | Test ECE | Test accuracy |
|---|---|---:|---:|
| Balanced | Mild augmentation | 0.019 | 0.6317 |
| Mild imbalance | Strong augmentation | 0.010 | 0.5349 |
| Severe imbalance | Strong augmentation | 0.345 | 0.2929 |

**Part I. Study 2 (MC Dropout, CIFAR-10).** Configuration selected by validation ECE:

| Scenario | Selected configuration | Test ECE | Test accuracy |
|---|---|---:|---:|
| Balanced | Base | 0.015 | 0.3788 |
| Mild imbalance | Base | 0.009 | 0.3723 |
| Severe imbalance | MC Dropout 0.8 | 0.222 | 0.1158 |

**Part II (Fashion-MNIST, test).**

| Model | Calibration | Accuracy | NLL | ECE | T |
|---|---|---:|---:|---:|---:|
| Cross-entropy | No TS | 0.8911 | 0.3294 | 0.0316 | — |
| Cross-entropy | With TS | 0.8911 | 0.3106 | **0.0056** | 1.332 |
| Focal γ=1 | No TS | 0.8897 | 0.3142 | 0.0065 | — |
| Focal γ=1 | With TS | 0.8897 | 0.3143 | **0.0045** | 0.986 |
| Focal γ=2 | No TS | 0.8845 | 0.3407 | 0.0403 | — |
| Focal γ=3 | No TS | 0.8851 | 0.3593 | 0.0768 | — |
| Focal γ=4 | No TS | 0.8796 | 0.3967 | 0.1056 | — |
| Focal γ=5 | No TS | 0.8818 | 0.4222 | 0.1323 | — |

Takeaways:

- Temperature Scaling cuts the cross-entropy ECE from 0.032 to 0.006 without changing accuracy, because it only rescales the logits.
- Focal Loss with γ=1 is already almost calibrated (T ≈ 1). Higher γ makes the model **underconfident**, and ECE gets steadily worse.
- Under severe imbalance, none of the Part I techniques achieves good calibration or good accuracy. In the moderate scenarios, augmentation improves calibration at the cost of accuracy.

### Repository layout

```
notebooks/
  01_calibration_augmentation_mc_dropout.ipynb
  02_calibration_temperature_scaling_focal_loss.ipynb
docs/
  report_part1_es.pdf      # Part I report (Spanish)
  report_part2_es.pdf      # Part II report (Spanish)
requirements.txt
```

### How to reproduce

Requirements: Python 3.12. A GPU is recommended (the notebooks were run on Google Colab). Part I trains many models and takes hours on CPU.

```bash
git clone https://github.com/lvs42/neural-network-calibration.git
cd neural-network-calibration
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook notebooks/
```

- The first code cell of each notebook contains `!pip install -q scikeras tensorflow …`, meant for Colab. If you already installed `requirements.txt`, remove that line so the TensorFlow version is not changed. `scikeras` is not used.
- The notebooks can also be opened directly in Colab: *File → Open notebook → GitHub*.

### Limitations

- One run per configuration, with no repeats over different seeds, so there are no confidence intervals. Re-running Part II on CPU with the `requirements.txt` versions changes the metrics only slightly (cross-entropy ECE 0.033 → 0.005 with TS), and the conclusions hold.
- Small models on grayscale CIFAR-10 give low absolute accuracy (≈ 0.12–0.73). The conclusions are about relative calibration, not raw performance.
- In Part I, each scenario runs in a cell that reuses global variables from earlier cells, so the notebook must be run in order.
- The instructors' template examples (CIFAR-10, Part II) are kept for reference but are not part of the author's own studies.

### Author

**Lucila Vázquez Soriano**. Assignments for unit 9 (Calibration) of the *Machine Learning* course, MSc in Data Science (University of Alicante), 2026. The starting templates were provided by the course instructors.

### License

Code released under the [MIT License](LICENSE). The starter templates provided by the course instructors belong to their authors.
