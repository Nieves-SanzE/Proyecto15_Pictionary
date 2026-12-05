# Proyecto 15. Pictionary contra la máquina

Reto número 15 del Tema 3 de Algoritmos y Arquitecturas para Procesado de Imágenes (UPM, curso 2026-2027).

Grupo D, formado por Alba Santos Santiago y Nieves Sanz Escribano.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1WIptihQvgRvQalGranC8E1hZXBEjJYQb?usp=sharing)

## El reto

¿Dibujamos como el resto del mundo? Con los dibujos de Quick, Draw! queremos saber qué dibujos nuestros reconoce la máquina y quién de las dos dibuja más estándar.

## Nuestra solución

1. **Preprocesado**: buscamos duplicados con dHash y correlación (no hay ninguno), binarizamos con umbral fijo para los descriptores de forma y, para las redes, invertimos el dibujo, añadimos 4 píxeles de margen y lo pasamos a 224x224 con interpolación bicúbica.
2. **Bloque A, características**: comparamos con el mismo kNN seis descriptores clásicos (HOG, forma, LBP, entropía local, GLCM y bolsa de palabras con SIFT) y sus combinaciones y tres redes preentrenadas (VGG16 cortada por los filtros y aplanada con PCA, ResNet-50 y CLIP ViT-B/32). También medimos la robustez y dibujamos el t-SNE.
3. **Bloque B, anotación**: CLIP zero-shot con siete formas de escribir la frase, entre ellas a sketch of y a photo of. Analizamos por qué CLIP confunde unas clases con otras (clases imán) y la anotación solo cuando CLIP está seguro, y comparamos a CLIP con nosotras etiquetando los mismos 50 dibujos.
4. **Bloque C, índice y reto**: metemos los embeddings de CLIP en un índice FAISS y clasificamos por kNN. Comparamos tiempos con la fuerza bruta, el KD-tree y los índices aproximados. Cada una hizo 10 dibujos con el ratón en unos 20 segundos, y los preparamos como los de Quick, Draw! (Otsu, mismo grosor de trazo y encuadre). Para saber quién dibuja más estándar medimos la tipicidad, la distancia media de cada dibujo a sus 10 vecinos de la misma clase pasada a percentil frente al test.
5. **Bloque D, demo**: una partida de Pictionary entre las dos en un lienzo de Colab.

## Datos

La fuente original es el [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) de Google, con licencia CC BY 4.0. Usamos los ficheros numpy_bitmap, con dibujos de 28x28 en gris.

El subconjunto tiene 10 categorías (cat, tiger, raccoon, apple, pear, sun, clock, house, car, umbrella) con 1000 dibujos por categoría elegidos al azar con semilla 0, 10000 en total. Los separamos en 800 de train y 200 de test por clase.

| Fichero en OneDrive | Contenido |
|---|---|
| [quickdraw_10cats.zip](https://upm365-my.sharepoint.com/:u:/g/personal/alba_santos_alumnos_upm_es/IQCZ2OfahzLjSLqqB98pA1hBAQrjNkrYcdJT9wPjSHkIIMw?e=weGK1f) | quickdraw_10cats.npz con los 10000 dibujos, sus etiquetas y su fila en el .npy original |
| [dibujos_propios.zip](https://upm365-my.sharepoint.com/:u:/g/personal/alba_santos_alumnos_upm_es/IQBLhEd6TxfLTJ50ZHbZVg2mAQTZhr6FfLPxO7KU85o687o?e=8NxoTI) | nuestros 20 dibujos (10 de cada una) en PNG |

El cuaderno descarga los dos zips solo, no hace falta bajarlos a mano.

## Resultados principales

Exactitud en test (2000 dibujos) del kNN con cada descriptor. k elegido por validación cruzada en train.

| Descriptor | Dimensión | kNN test | F1 macro |
|---|---|---|---|
| CLIP ViT-B/32 | 512 | 0.868 | 0.868 |
| VGG16 (block5_pool aplanado + PCA 512) | 512 | 0.860 | 0.858 |
| ResNet-50 | 2048 | 0.833 | 0.829 |
| HOG + forma + entropía | 409 | 0.826 | 0.824 |
| HOG | 324 | 0.807 | 0.806 |
| LBP | 160 | 0.775 | 0.770 |
| Píxeles (referencia) | 784 | 0.772 | 0.764 |
| Entropía local | 49 | 0.760 | 0.758 |
| BoVW (SIFT) | 128 | 0.692 | 0.689 |
| Forma | 36 | 0.684 | 0.679 |
| GLCM | 8 | 0.486 | 0.479 |

| Bloque | Resultado |
|---|---|
| B, CLIP zero-shot (a drawing of) | 0.620 en test, frente a 0.868 del kNN con los mismos embeddings |
| B, zero-shot con confianza de 0.9 o más | anota el 31 % de los dibujos y acierta el 94.5 % |
| B, humanos con 50 dibujos | Alba 0.80, Nieves 0.80, CLIP zero-shot 0.56 y kNN 0.88 |
| C, kNN sobre FAISS IndexFlatL2 (CLIP) | 0.868, P@10 0.819, mAP 0.564, 0.18 ms por consulta |
| Reto, dibujos reconocidos | 18 de 20 con CLIP (9 de cada una), 17 con el clásico, 14 con zero-shot |
| Reto, tipicidad media (percentil con CLIP) | Alba 65.0, Nieves 32.6 |

La máquina reconoce 18 de nuestros 20 dibujos y solo falla en dos animales (el mapache de Alba y el tigre de Nieves). Alba dibuja más estándar, porque es más típica en 8 de las 10 clases y con los dos descriptores.

## Cómo reproducir los resultados

1. Abrir el cuaderno con el botón Open in Colab.
2. En Entorno de ejecución, cambiar el tipo de entorno a GPU T4.
3. Entorno de ejecución, Ejecutar todas. El cuaderno descarga los datos de OneDrive e instala faiss-cpu, y el resto de librerías ya vienen en Colab.
4. La partida del bloque D se juega en la última celda y solo funciona en Colab, porque usa un lienzo interactivo.

Todo usa la semilla 0, así que las cifras salen iguales salvo los tiempos y pequeñas variaciones de k-means en BoVW. Para ejecutarlo en local hay que instalar requirements.txt.

## Contenido del repositorio

| Fichero | Qué es |
|---|---|
| Proyecto15_Pictionary_Alba_y_Nieves.ipynb | el cuaderno de Colab con todas las salidas |
| requirements.txt | librerías usadas |
| Proyecto15_Pictionary_presentacion.pdf | diapositivas de la presentación |
| README.md | este fichero |

El [vídeo de la demo](https://upm365-my.sharepoint.com/:v:/g/personal/alba_santos_alumnos_upm_es/IQAGi2HB57YvQY64da9-oo-oAS8EKpicvcElsnkITGw8ols?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=gwYXSb) también está en OneDrive.
