# adjacent-bearing-faults-ml




# Dealing with data

Para ejecutar los scripts de Python con los modelos y realizar las clasificaciones, hay dos maneras de obtener los datos:

1. **Regenerar los datos desde cero.** Se ejecuta todo el proceso, desde la descarga de los datos en bruto hasta obtener los datasets procesados.
2. **Usar los archivos ya procesados.** Cada directorio incluye sus datos comprimidos: solo hay que descomprimirlos.

## Opción 1: regenerar los datos
Ver el `README.md` de [`/data/`](./data/)

## Opción 2: usar los archivos ya procesados

Hay dos directorios con datos comprimidos: `classifiers_extracted_features/` y `classifiers_raw_data/`. En ambos hay una versión del dataset para el LSTM y otra para el resto de los modelos.

### `classifiers_extracted_features/`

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

### `classifiers_raw_data/`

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


Example Decompress: 

`cat data.tar.xz.part_* > data.tar.xz`
`tar -xJf data.tar.xz`