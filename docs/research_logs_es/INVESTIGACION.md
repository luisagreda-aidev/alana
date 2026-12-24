# ALANA 0.1 · Una red que calcula cómo habría aprendido sin cada fuente

**Pregunta de investigación.** ¿Se puede hacer que una neurona comunique qué parte del entrenamiento podría cambiar su salida, con un coste por consulta independiente del número de bloques de entrenamiento para un circuito fijo?

El primer prototipo responde afirmativamente para aprendizaje local por presencia y la omisión de un bloque cada vez. La segunda pregunta es si esa información es útil. En 7.175 huecos de español, la red evitó 117 errores a cambio de renunciar a 293 aciertos. Un perceptrón promediado cometió 14 errores menos al poder elegir la misma cantidad de respuestas. La razón para seguir desarrollando ALANA es que explica exactamente su sensibilidad a los datos a un coste acotado. La ventaja predictiva queda pendiente.

[Demostración interactiva](ALANA.html) · [Procedimiento reproducible](README.md) · [Diseño previo a la medición](PROTOCOLO.md) · [Especificación en Lean](Alana.lean)

## 1. Qué se hizo antes

Revisión dirigida de publicaciones y preprints, con corte el 22 de diciembre de 2026. Se buscaron antecedentes en redes RAM, circuitos lógicos, atribución de datos, clasificación selectiva, procedencia y simulación de fallos. Es una revisión técnica selectiva. Una búsqueda bibliográfica por sí sola no establece prioridad mundial ni patentabilidad.

| Línea | Qué demuestra o propone el trabajo | Qué cambia en ALANA |
|---|---|---|
| Redes de memoria | Carneiro, França y Lima aplicaron WiSARD al etiquetado gramatical multilingüe y al aprendizaje incremental. [Neural Networks, 2015](https://doi.org/10.1016/j.neunet.2015.02.012) | La novedad propuesta se concentra en lo que emite la celda ante retiradas de datos. El lenguaje con RAM ya tiene precedentes. |
| Aprendizaje de estructura | Gaier y Ha exploran topologías con un peso común evaluado en varios valores. [NeurIPS, 2019](https://proceedings.neurips.cc/paper/2019/hash/e98741479a7b998f88b8f8c9f0b6b6f1-Abstract.html) | En el prototipo la topología queda fija. Los datos cambian los estados de evidencia de las conexiones. |
| Hardware sin pesos | BTHOWeN usa filtros de Bloom con recuentos y codificación para reducir memoria en clasificación. [Susskind et al., 2022](https://arxiv.org/abs/2203.01479) | ALANA conserva claves exactas. Una colisión sin resolver invalidaría la interpretación de las omisiones. La energía requiere medición propia. |
| Redes lógicas | Petersen et al. entrenan compuertas con relajaciones diferenciables y extienden la idea a convoluciones. [NeurIPS 2022](https://papers.nips.cc/paper/2022/hash/0d3496dd0cec77a999c98d35003203ca-Abstract-Conference.html), [NeurIPS 2024](https://arxiv.org/abs/2411.04732) | En ALANA el aprendizaje es una actualización discreta idempotente. La capa de composición aún se diseña a mano. |
| Lenguaje secuencial | Bührer et al. exploran recurrencia con compuertas lógicas y traducción. [Preprint, 2025](https://arxiv.org/abs/2508.06097) | El prototipo actual carece de estado recurrente. Este antecedente motiva un ensayo causal. |
| Entrenamiento local | TsetlinWiSARD combina autómatas con redes sin pesos y ensaya una implementación en FPGA. [Duan et al., preprint, 2026](https://arxiv.org/abs/2603.24186) | El estado mínimo de ALANA responde a una pregunta específica de procedencia. No mide la frecuencia de la clase. |
| Preentrenamiento booleano | Cheng y Zhao comunican hasta 155 millones de compuertas y 20 millones de tokens con BoolGPT. El tronco emplea compuertas y gradientes aproximados. Las matrices de entrada y salida se optimizan con Adam. [Método y controles, preprint, 2026](https://arxiv.org/html/2612.25444v1) | Sustituir multiplicaciones por lógica ya es una línea activa. ALANA investiga aprendizaje local y omisiones exactas. Su tarea es mucho más pequeña. |
| Procedencia y recomputación | Green et al. formalizan la procedencia de consultas mediante semianillos. Differential Dataflow desarrolla la actualización incremental de cálculos. [Green et al., 2007](https://web.cs.ucdavis.edu/~green/papers/pods07.pdf), [McSherry et al., 2013](https://www.microsoft.com/en-us/research/publication/differential-dataflow/) | La procedencia necesaria para una retirada se comprime en el mismo estado que aprende cada celda. Se pierde el historial completo. |
| Simulación de fallos | La propagación de efectos individuales en circuitos tiene antecedentes desde Armstrong. BEADS propaga cambios que sobreviven al enmascaramiento lógico. [Armstrong, 1972](https://doi.org/10.1109/T-C.1972.223542), [Sun et al., preprint, 2026](https://arxiv.org/abs/2612.34427) | Es el antecedente mecánico más cercano. Aquí un identificador altera simultáneamente todas las celdas que aprendieron del mismo grupo. |
| Influencia de datos | CIGMA estima influencia de ejemplos sobre fragmentos. Sindlinger et al. estudian cambios de incertidumbre al retirar ejemplos con aproximaciones de Laplace. [CIGMA, 2026](https://doi.org/10.1016/j.future.2026.108680), [preprint, 2026](https://arxiv.org/abs/2612.15174) | ALANA calcula exactamente el valor discreto alternativo para su propia regla restringida. No estima probabilidades ni influencia sobre modelos arbitrarios. |
| Fiabilidad y olvido | Balcan et al. estudian garantías de corrección bajo contaminación acotada. Guo et al. formalizan eliminación certificada de datos. [COLT, 2022](https://proceedings.mlr.press/v178/balcan22a.html), [ICML, 2020](https://proceedings.mlr.press/v119/guo20c.html) | ALANA tiene una garantía más estrecha. Simula la salida de una omisión. No certifica verdad ni elimina físicamente la influencia de un grupo para futuros entrenamientos. |

**Aporte propuesto para contrastar.** Unir una sinapsis de presencia con estado mínimo por polaridad, activaciones que conservan la identidad de una retirada compartida y una regla de abstención al final de la red. No identifiqué esta combinación exacta en los trabajos revisados. Cada componente tiene antecedentes. La prueba de interés es si esta combinación ofrece una frontera de coste, cobertura y trazabilidad útil frente a métodos más simples.

## 2. Cómo aprende una neurona

Cada dirección aprende dos atributos del artículo, masculino o femenino y singular o plural. Por cada valor posible de cada atributo guarda uno de tres tipos de estado.

| Estado | Al llegar otro ejemplo del grupo g | Al simular la retirada de s |
|---|---|---|
| Vacío | Pasa a único(g) | Sin evidencia |
| Único(i) | Conserva i si g = i. En otro caso pasa a múltiple | Hay evidencia si i ≠ s |
| Múltiple | Sigue múltiple | Siempre queda evidencia |

Diez mil copias procedentes del mismo grupo cuentan como un único apoyo. Si hay evidencia para ambos valores de un atributo o para ninguno, la celda entrega desconocido. La separación por bits permite conservar el número aunque el género sea ambiguo. Puede producir combinaciones que nunca se observaron juntas.

**Por qué basta esa memoria.** Para G grupos hay G + 2 estados distinguibles por polaridad. Vacío se distingue del resto sin retirar nada. Único(i) se distingue de cualquier otro único y de múltiple retirando i. Con al menos dos grupos todos los estados son alcanzables. Cualquier resumen determinista que deba responder exactamente a estas mismas preguntas sobre presencia requiere distinguirlos. Con 29 bloques bastan 5 bits por polaridad y 20 por dirección para una implementación empaquetada. Es una cota para los estados, excluyendo índices, claves y almacenamiento del programa. Python utiliza más memoria.

**Qué se transmite.** Cada señal consiste en la salida inicial y un mapa disperso de excepciones. Para combinar dos señales, la compuerta evalúa el valor inicial y vuelve a evaluarse para cada identificador de la unión de excepciones. Usa ese mismo identificador en ambas entradas y conserva solo cambios de salida. Una retirada que afecte a dos ramas se aplica a ambas a la vez.

Ejemplo mínimo. Dos ramas producen 1 gracias al bloque 7. Al retirarlo, ambas recurren a 0. Una compuerta de igualdad sigue dando verdadero. Una regla que rechazara cada cambio interno perdería la respuesta. En los datos, exigir estabilidad de todas las ramas deja 3.089 respuestas. Exigirla solo en la salida deja 6.189. Las respuestas adicionales también incluyen errores.

**Red implementada.** Para cada ventana se consultan como máximo 12 direcciones. Una codifica la palabra posterior completa, cinco sus sufijos, tres combinan la palabra anterior con sufijos y tres combinan sufijos de las dos palabras posteriores. Cada rama conserva el primer valor determinado, empezando por la clave más específica. La palabra completa tiene prioridad por atributo. Cuando falla, votan las otras ramas. Un empate deja el atributo desconocido. La red responde solo si determina ambos atributos y ninguna retirada individual altera el artículo.

La representación de la tarea, las cuatro ramas, la prioridad y el voto son decisiones humanas. ALANA aprende sus asociaciones por exposición supervisada a artículos presentes en los textos. El sistema todavía no descubre por sí mismo la gramática ni un objetivo de aprendizaje.

## 3. Prueba formal y coste

[Alana.lean](Alana.lean) verifica las actualizaciones incrementales, la equivalencia con el historial completo al omitir un grupo, la distinción de estados, la propagación en compuertas, la equivalencia del circuito con el recálculo, la estabilidad y una cota de identificadores. La prueba usa un árbol de compuertas binarias booleanas puras, que permite repetir subcircuitos. La implementación usa valores opcionales y otras compuertas. Su correspondencia completa con Lean queda abierta. El [oráculo independiente](oraculo.py) comprueba el comportamiento concreto en todos los ejemplos y omisiones. [Registro de axiomas](resultados/lean.log) y [control negativo](resultados/negativo.log).

Con direcciones de longitud acotada y acceso medio constante a tablas, aprender N ventanas cuesta O(N) para la red fija. Si crece la longitud de las palabras, también cuenta el coste de leerlas e indexarlas. Hay 48 estados de polaridad consultables por ventana como máximo. Cada uno aporta a lo sumo un identificador candidato. El mapa de salida tuvo entre 0 y 4 identificadores en estos exámenes. La memoria de los estados escala con las direcciones distintas U como O(U log(G+2)) bits más las claves.

Para un circuito general de C compuertas de aridad acotada y L hojas, una cota sencilla con tablas hash es O(C·L) por consulta si cada compuerta procesa todas las excepciones alcanzables. Crecer en profundidad o extender las dependencias a todo el historial puede reintroducir trabajo cuadrático. La ausencia de atención global se ha conseguido aquí con una ventana muy corta. La equivalencia formal por sí sola no demuestra tiempos de ejecución.

## 4. Experimento y resultados

La red aprendió de 38.347 artículos en 380.399 palabras de GSD train tras deduplicar. Las pruebas usaron 11.996 palabras de GSD test y 53.596 de AnCora test. Las etiquetas de categoría gramatical solo seleccionaron los huecos. La entrada constó de una palabra anterior y dos posteriores. Las palabras siguen la segmentación del corpus, que puede descomponer contracciones. No se generó prosa libre.

| Método | Respuestas GSD / 1.215 | Errores GSD | Respuestas AnCora / 5.960 | Errores AnCora |
|---|---:|---:|---:|---:|
| Clase más frecuente | 1.215 | 653 | 5.960 | 3.282 |
| Perceptrón con todas las respuestas | 1.215 | 75 | 5.960 | 388 |
| ALANA sin filtro final | 1.140 | 40 | 5.459 | 227 |
| ALANA con todas las ramas estables | 545 | 13 | 2.544 | 44 |
| **ALANA con salida estable** | **1.079** | **30** | **5.110** | **120** |
| Perceptrón a igual cobertura | 1.079 | 23 | 5.110 | 113 |
| ALANA con etiquetas barajadas | 122 | 74 | 627 | 408 |

**Qué ganó.** La tasa de error entre respuestas bajó del 4,05 % al 2,42 %. La cobertura bajó del 91,97 % al 86,26 %. De las 410 respuestas retenidas por el filtro, 117 eran erróneas. El filtro resulta más útil si equivocarse cuesta bastante más que dejar una pregunta pendiente. Su umbral de equilibrio en esta muestra es un coste por abstención inferior al 28,54 % del coste de errar, suponiendo coste cero por acertar.

**Qué perdió.** El perceptrón promediado seleccionó sus propias 6.189 respuestas por margen y cometió 136 errores. Sobre las mismas preguntas elegidas por ALANA cometió 167. Son dos comparaciones distintas. A igual cobertura el perceptrón gana en ambos corpus. En los huecos cuya primera palabra posterior nunca había ocupado esa posición durante el entrenamiento, ALANA acertó 847 de 917 respuestas sobre 1.267 casos. El perceptrón acertó 870 de 917 a cobertura igualada dentro del subconjunto. Estos resultados son descriptivos. No permiten afirmar una superioridad estadística general.

**Un acierto y un fallo.** En «que ___ millones de», quitar el bloque 19 cambia «las» por «los». La red decide abstenerse. En «que ___ virus necesitan», tres ramas sugieren singular y el contexto derecho carece de una señal determinada. La salida «el» resiste las retiradas y es errónea. [Explorar las dos situaciones](ALANA.html).

**Comprobación independiente.** Una implementación alternativa reconstruyó tablas de conjuntos de cuatro clases. Comparó 7.175 salidas iniciales y 208.075 salidas tras las 29 retiradas. Cero discrepancias. Las ejecuciones de referencia tardaron en total 25,80 s frente a 4,34 s para un entrenamiento y la propagación de ALANA en esa corrida. Las implementaciones difieren y la referencia repite trabajo. Este tiempo sirve para valorar el coste de la auditoría local. [Registro por bloque](resultados/oraculo.json).

**Dependencia del agrupamiento.** En un control posterior, cambiar de 29 bloques a 12.256 oraciones con artículos modificó 19 decisiones. Reasignar las oraciones aleatoriamente a 29 bloques modificó 33. Un único bloque para todo el entrenamiento produjo abstención total. Los grupos proceden del identificador del corpus y no garantizan independencia de autores o fuentes. [Sensibilidad](resultados/sensibilidad.json).

| Ventanas de aprendizaje | Direcciones | Entrenamiento mediano en ms | Consulta mediana en µs |
|---:|---:|---:|---:|
| 1.000 | 5.407 | 61 | 262 |
| 4.000 | 14.859 | 244 | 258 |
| 16.000 | 38.173 | 1.185 | 229 |
| 38.347 | 68.010 | 2.358 | 209 |

Tres rondas por tamaño y 512 ventanas de consulta fijas. La variabilidad del equipo impide inferir aceleración con escala. El modelo comprimido ocupa 364.516 bytes en disco. El uso real en RAM incluye los objetos de Python. No se midieron julios, GPU, textos de contexto largo ni rendimiento frente a Transformers. [Métricas completas](resultados/metricas.json) · [GSD](resultados/gsd.csv) · [AnCora](resultados/ancora.csv).

## 5. Qué falta inventar y cómo decidir si vale la pena

1. **Aprender cuándo dejar de confiar en la memoria léxica.** Probar una neurona adicional que aprenda, en particiones de entrenamiento separadas, cuándo la concordancia verbal contradice la palabra memorizada. Evaluar nuevos sustantivos ambiguos y verbos nunca emparejados. Si la nueva neurona aprende de salidas internas, retirar una fuente también puede cambiar su entrenamiento. Habrá que propagar ese efecto o renunciar a la garantía.
2. **Aprender representaciones.** Permitir que pares de ramas propongan patrones por desacuerdos repetidos. Aceptar uno si reduce errores en bloques reservados y compensa su coste de memoria. Congelar el diseño antes de una prueba externa nueva. Compararlo con reglas simples, un clasificador lineal y redes RAM estándar.
3. **Escalar sin perder la trazabilidad.** Probar una memoria recurrente de tamaño fijo con ventanas de distintas duraciones. Medir el crecimiento de identificadores vivos por token. Si se descartan excepciones por presupuesto, propagar un estado de auditoría incompleta y abstenerse. Para dos omisiones, medir explícitamente el coste combinatorio. La versión actual puede confundir dos únicos apoyos con cualquier cantidad mayor.
4. **Cambiar de tarea.** Entrenar causalmente, sin contexto futuro, con vocabulario y particiones idénticos para todas las referencias. Publicar cobertura, error, bytes por símbolo y pérdida logarítmica solo si se define una distribución normalizada. Incluir un modelo n-grama y un Transformer pequeño. Medir energía con contador físico y tiempos de pared, carga y memoria por separado.

**Criterio para continuar.** Antes de invertir en preentrenamiento grande, exigir cero discrepancias al retirar grupos y reducir el error frente al perceptrón a igual cobertura en dos corpus nuevos, o demostrar que el coste de auditoría exacta compensa la diferencia. Un fallo del recálculo invalida la garantía experimental de esa versión. Una mejora limitada a estas mismas frases se considerará ajuste al desarrollo.
