# adjacent-bearing-faults-ml

Clasificación de escenarios de fallas simples y dobles en un sistema rotatorio con rodamientos contiguos, usando características de tiempo, frecuencia e híbridas extraídas de señales de vibración.

> Proyecto de tesis de **Ingeniería en Informática**, **Facultad Politécnica - Universidad Nacional de Asunción**, **2026**.\
> Autor: **Arturo Gabriel Jara Eichenbrenner** · Tutores: **D. Sc. Ing. Diego P. Pinto-Roa** y **D. Sc. Ing. Carlos Domingo Méndez Gaona**

[Libro de tesis](docs/Libro_Tesis_Arturo_Jara.pdf) · [Dataset](https://figshare.com/articles/dataset/Single_and_Double_Fault_Scenarios_for_a_Rotary_Machine/22693120)

## Tabla de contenidos
 
[[_TOC_]]
 
## Resumen
 
La detección de fallas en rodamientos se ha estudiado ampliamente, en general validando con un solo rodamiento o un solo sensor de vibración. Este proyecto aborda dos escenarios poco explorados:
 
- La adquisición **multiaxial** de señales sobre un mismo rodamiento.
- La presencia de **dos rodamientos en el mismo eje**, que actúan como ruido mutuo.
 
Se comparan cinco clasificadores sobre 21 clases (20 escenarios de falla y 1 sin falla). El mejor resultado lo obtuvo **SVM con características en el dominio del tiempo**.

### Escenarios de falla
 
El banco siempre tiene dos rodamientos. Los tipos de falla son anillo interno (*Inner*), anillo externo (*Outer*), elemento rodante (*Ball*) y combinación (*Combination*), y pueden aparecer en cualquiera de los dos.
 
| ID | Rodamiento 1 | Rodamiento 2 |
|---|---|---|
| (a) | Sin falla | Sin falla |
| (b) | Combinación | Anillo interno |
| (c) | Combinación | Elemento rodante |
| (d) | Combinación | Anillo externo |
| (e) | Anillo interno | Combinación |
| (f) | Anillo interno | Elemento rodante |
| (g) | Anillo interno | Anillo externo |
| (h) | Elemento rodante | Combinación |
| (i) | Elemento rodante | Anillo interno |
| (j) | Elemento rodante | Anillo externo |
| (k) | Anillo externo | Combinación |
| (l) | Anillo externo | Anillo interno |
| (m) | Anillo externo | Elemento rodante |
| (n) | Combinación | Sin falla |
| (o) | Anillo interno | Sin falla |
| (p) | Elemento rodante | Sin falla |
| (q) | Anillo externo | Sin falla |
| (r) | Sin falla | Combinación |
| (s) | Sin falla | Anillo interno |
| (t) | Sin falla | Elemento rodante |
| (u) | Sin falla | Anillo externo |
 
En total son 21 escenarios: 1 sin falla (a), 12 con falla en ambos rodamientos (b–m) y 8 con falla en un solo rodamiento (n–u).


## Metodología

1. **Características:**
   - Tiempo: [lista, por ejemplo RMS, curtosis, autocorrelación]
   - Frecuencia (FFT): [lista]
   - Híbridas: [cómo se combinan]
2. **Modelos:** Decision Tree, Random Forest, SVM, MLP y LSTM.
3. **Optimización:** Grid Search con validación cruzada de [K] particiones.
4. **Evaluación:** precisión, recall, F1-score y área bajo la curva precisión-recall.
5. **Interpretabilidad:** SHapley Additive exPlanations (SHAP).

## Resultados
 
Mejor modelo: **SVM con características en el dominio del tiempo**.
 
| Métrica | Valor |
|---|---|
| Precisión | 99,47 % |
| Recall | 99,47 % |
| F1-score | 99,47 % |
| Área bajo la curva precisión-recall | 99,48 % |

### Matriz de confusión
 
![Matriz de confusión del SVM con características de tiempo](docs/img/confusion_matrix.png)
 
Matriz de confusión del SVM con características del dominio del tiempo sobre los 21 escenarios.
Las filas corresponden a la clase real y las columnas a la clase predicha; la diagonal
muestra los aciertos y los valores fuera de ella, las confusiones entre escenarios.


### Interpretabilidad (SHAP)

![Importancia media SHAP por clase para SVM con características de tiempo](docs/img/grouped_shap_stacked_bar.png)

Las 38 características del dominio del tiempo ordenadas de mayor a menor, de 
acuerdo a su influencia en el SVM.
La longitud de cada barra es la suma de los valores SHAP absolutos medios,
y cada color indica el aporte en una clase. El análisis completo está en el
[libro de tesis](docs/Libro_Tesis_Arturo_Jara.pdf).


## Trabajando con datos
Para ejecutar los scripts de Python con los modelos y realizar las clasificaciones, hay dos maneras de obtener los datos:

1. **Regenerar los datos desde cero.** Se ejecuta todo el proceso, desde la descarga de los datos en bruto hasta obtener los datasets procesados.
2. **Usar los archivos ya procesados.** Cada directorio incluye sus datos comprimidos: solo hay que descomprimirlos.

### Opción 1: regenerar los datos
Ver el `README.md` de [`/data/`](./data/)

### Opción 2: usar los archivos ya procesados

Hay dos directorios con datos comprimidos: `classifiers_extracted_features/` y `classifiers_raw_data/`. En ambos hay una versión del dataset para el LSTM y otra para el resto de los modelos.

#### `classifiers_extracted_features/`

**Dataset para el LSTM:**

```bash
cd ./classifiers_extracted_features/
cat ./compressed/data_lstm.tar.xz.part_* > ./compressed/data_lstm.tar.xz
mkdir -p ./data_lstm && tar -xJf ./compressed/data_lstm.tar.xz -C ./data_lstm/
```

**Dataset para los demás modelos:**

```bash
cd ./classifiers_extracted_features/
mkdir -p ./data && tar -xJf ./compressed/data.tar.xz -C ./data/
```

#### `classifiers_raw_data/`

**Dataset para el LSTM:**

```bash
cd ./classifiers_raw_data/
cat ./compressed/data_lstm.tar.xz.part_* > ./compressed/data_lstm.tar.xz
mkdir -p ./data_lstm && tar -xJf ./compressed/data_lstm.tar.xz -C ./data_lstm/
```

**Dataset para los demás modelos:**

```bash
cd ./classifiers_raw_data/
cat ./compressed/data.tar.xz.part_* > ./compressed/data.tar.xz
mkdir -p ./data && tar -xJf ./compressed/data.tar.xz -C ./data/
```