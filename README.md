# SpamGuard AI

Prototipo académico en español para explorar la clasificación de SMS legítimos y spam con procesamiento de lenguaje natural. El clasificador se entrena con **SMS Spam Collection** de UCI, cuyos mensajes están en inglés. No es una herramienta de ciberseguridad certificada ni garantiza que un mensaje sea seguro.

## Requisitos y ejecución local

Se recomienda Python 3.12. En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

En la primera ejecución, `src.train` descarga y extrae `SMSSpamCollection` desde UCI a `data/raw/`. Los archivos de datos, modelos serializados, salidas con textos y resultados locales están excluidos de Git. La fuente debe atribuirse a UCI y conservar sus condiciones de uso al redistribuirla.

## Experimento

- Clase positiva: spam (`1`); mensaje legítimo (`ham`) es `0`.
- Semilla: 42; separación de prueba agrupada por texto idéntico.
- Modelos: Dummy mayoritario, Multinomial Naive Bayes y regresión logística.
- TF-IDF permanece dentro del pipeline para evitar ajustar el vocabulario con los datos de validación o prueba.
- La logística se selecciona con validación cruzada en entrenamiento; la partición de prueba se usa para la evaluación final.

El script escribe métricas, configuración, predicciones y figuras en `results/`; el modelo queda en `models/`. El notebook de exploración se conserva en la copia local del proyecto y puede ejecutarse con el mismo entorno.

## Privacidad y alcance

No se deben pegar mensajes privados, códigos de autenticación, información financiera ni datos de terceras personas. La aplicación no guarda deliberadamente la entrada en una base de datos, pero cualquier despliegue debe revisar registros, tráfico y condiciones del proveedor. Este modelo refleja un corpus histórico de SMS en inglés: no se ha validado para español, mensajes actuales ni escenarios operativos. La salida es solo una señal de revisión humana.

## Estructura principal

```text
app.py                  Aplicación Streamlit
src/pipeline.py         Datos, auditoría, entrenamiento y evaluación
src/train.py            Ejecución reproducible del experimento
tests/                  Pruebas funcionales
requirements.txt        Dependencias
```

Los documentos académicos, la presentación y las evidencias personales se entregan por separado y no forman parte de este repositorio público. Para reproducir la instalación, consulta las instrucciones anteriores. No se incluye aquí el corpus ni el modelo entrenado.

