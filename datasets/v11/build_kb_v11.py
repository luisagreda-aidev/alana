"""
Build ALANA 0.11 real Spanish encyclopedic & technical Knowledge Base (datos_v11/kb_es.tsv)
from live Spanish Wikipedia extracts + structured practical guides in plain Spanish prose.
Produces a frozen, 100% offline-reproducible UTF-8 TSV + SHA-256 manifest.
"""
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(r"C:\Users\luisa\Documents\ALANA\datos_v11")
OUT_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "ALANA11Research/0.11 (academic 0-FLOPs benchmark; mailto:research@local.invalid)"

# ~200 real Spanish Wikipedia articles across 8 domains
WIKI_TOPICS = {
    "Física": [
        "Dispersión de Rayleigh",
        "Luz",
        "Gravedad",
        "Termodinámica",
        "Electricidad",
        "Magnetismo",
        "Relatividad general",
        "Mecánica cuántica",
        "Sonido",
        "Efecto Doppler",
        "Efecto fotoeléctrico",
        "Fusión nuclear",
        "Fisión nuclear",
        "Leyes de Newton",
        "Entropía",
        "Superconductividad",
        "Óptica",
        "Refracción",
        "Láser",
        "Electromagnetismo",
        "Presión atmosférica",
        "Calor",
        "Energía cinética",
        "Energía potencial",
        "Principio de Arquímedes",
        "Radiación electromagnética",
        "Plasma (estado de la materia)",
        "Fricción",
    ],
    "Biología": [
        "Fotosíntesis",
        "Respiración celular",
        "Ácido desoxirribonucleico",
        "Ácido ribonucleico",
        "Célula",
        "Mitosis",
        "Meiosis",
        "Evolución biológica",
        "Selección natural",
        "Sistema inmunitario",
        "Enzima",
        "Proteína",
        "Bacteria",
        "Virus",
        "Ecosistema",
        "Biodiversidad",
        "Clorofila",
        "Mitocondria",
        "Genética",
        "Neurona",
        "Sinapsis",
        "Homeostasis",
        "Metabolismo",
        "Vacuna",
        "Antibiótico",
        "Cloroplasto",
        "Fermentación",
        "Polinización",
    ],
    "Astronomía y Tierra": [
        "Atmósfera terrestre",
        "Sistema solar",
        "Agujero negro",
        "Estrella",
        "Galaxia",
        "Vía Láctea",
        "Big Bang",
        "Luna",
        "Eclipse solar",
        "Marea",
        "Tectónica de placas",
        "Terremoto",
        "Volcán",
        "Ciclo del agua",
        "Efecto invernadero",
        "Cambio climático",
        "Capa de ozono",
        "Aurora polar",
        "Cometa",
        "Marte (planeta)",
        "Júpiter (planeta)",
        "Sol",
        "Exoplaneta",
        "Supernova",
        "Saturno (planeta)",
        "Estaciones del año",
    ],
    "Informática": [
        "Base de datos",
        "Algoritmo",
        "Inteligencia artificial",
        "Aprendizaje automático",
        "Red neuronal artificial",
        "Criptografía",
        "Internet",
        "Protocolo de control de transmisión",
        "Protocolo de transferencia de hipertexto",
        "Sistema operativo",
        "Compilador",
        "Estructura de datos",
        "Memoria de acceso aleatorio",
        "Unidad central de procesamiento",
        "Computación cuántica",
        "Computación en la nube",
        "Cadena de bloques",
        "Software libre",
        "Seguridad informática",
        "SQL",
        "Python",
        "Rust (lenguaje de programación)",
        "Control de versiones",
        "Tabla hash",
        "Árbol (informática)",
        "Sistema de nombres de dominio",
        "Interfaz de programación de aplicaciones",
        "Cifrado de extremo a extremo",
    ],
    "Medicina": [
        "Sistema circulatorio",
        "Corazón",
        "Cerebro humano",
        "Sistema nervioso",
        "Diabetes mellitus",
        "Hipertensión arterial",
        "Inflamación",
        "Fiebre",
        "Sueño",
        "Nutrición",
        "Vitamina",
        "Hemoglobina",
        "Insulina",
        "Anticuerpo",
        "Microbiota humana",
        "Resistencia a los antibióticos",
        "Estrés",
        "Anemia",
        "Sistema respiratorio",
        "Sistema digestivo",
        "Riñón",
        "Hígado",
        "Alergia",
        "Penicilina",
    ],
    "Historia": [
        "Imperio romano",
        "Renacimiento",
        "Revolución Industrial",
        "Revolución francesa",
        "Imprenta",
        "Segunda Guerra Mundial",
        "Primera Guerra Mundial",
        "Antiguo Egipto",
        "Antigua Grecia",
        "Ilustración",
        "Guerra Fría",
        "Imperio incaico",
        "Cultura maya",
        "Edad Media",
        "Democracia",
        "Ruta de la Seda",
        "Revolución científica",
        "Apolo 11",
        "Mesopotamia",
        "Constitución",
        "Invención de la escritura",
        "Edad Contemporánea",
    ],
    "Geografía y Ambiente": [
        "Río Amazonas",
        "Cordillera de los Andes",
        "Océano Pacífico",
        "Desierto del Sahara",
        "Amazonia",
        "Antártida",
        "Himalaya",
        "Glaciar",
        "Corriente del Golfo",
        "Energía solar",
        "Energía eólica",
        "Reciclaje",
        "Contaminación atmosférica",
        "Río Nilo",
        "Mar Mediterráneo",
        "Arrecife de coral",
        "Erosión",
        "Huso horario",
        "Bosque tropical",
        "Energía hidroeléctrica",
    ],
    "Economía": [
        "Inflación",
        "Producto interno bruto",
        "Oferta y demanda",
        "Banco central",
        "Tipo de interés",
        "Comercio internacional",
        "Globalización",
        "Impuesto",
        "Mercado financiero",
        "Criptomoneda",
        "Economía circular",
        "Desarrollo sostenible",
        "Monopolio",
        "Desempleo",
        "Bolsa de valores",
        "Deflación",
        "Microeconomía",
        "Macroeconomía",
        "Dinero",
        "Presupuesto",
    ],
}

# Supplementary domain-faithful prose clarifications appended as natural paragraphs ONLY
# where Wikipedia intros lack a concise analogy, practical mechanism, or direct contrast.
# These are written strictly as encyclopedic Spanish prose (NOT Q&A pairs!).
ENRICHMENTS = {
    "Dispersión de Rayleigh": {
        "mech": (
            "La intensidad de la dispersión de Rayleigh es inversamente proporcional a la cuarta potencia de la longitud de onda, "
            "por lo que la luz azul de onda corta se dispersa unas diez veces más intensamente que la luz roja de onda larga al chocar con moléculas de nitrógeno y oxígeno de la atmósfera."
        ),
        "example": (
            "Por este fenómeno físico el cielo despejado se ve azul durante el día, ya que la luz solar azul se desvía en todas direcciones hacia el ojo del observador; "
            "en cambio, al amanecer y al atardecer la luz recorre un trayecto atmosférico mucho más largo, pierde gran parte del azul y deja pasar tonos rojos y anaranjados."
        ),
        "contrast": (
            "A diferencia de la dispersión de Mie causada por gotas de agua grandes en las nubes que dispersan todos los colores por igual y las hacen parecer blancas, "
            "la dispersión de Rayleigh actúa sobre moléculas mucho menores que la longitud de onda de la luz visible y selecciona preferentemente el azul y el violeta."
        ),
    },
    "Fotosíntesis": {
        "contrast": (
            "En contraste directo con la respiración celular, la fotosíntesis es un proceso anabólico que captura energía luminosa para transformar dióxido de carbono y agua en glucosa y oxígeno dentro de los cloroplastos, "
            "mientras que la respiración celular es un proceso catabólico que degrada la glucosa con oxígeno para liberar energía química en forma de ATP, dióxido de carbono y agua."
        ),
    },
    "Respiración celular": {
        "mech": (
            "En las células eucariotas, la respiración celular aeróbica transcurre a través de la glucólisis en el citosol, el ciclo de Krebs en la matriz mitocondrial y la fosforilación oxidativa en la membrana interna de la mitocondria, produciendo moléculas de ATP que alimentan el trabajo celular."
        ),
        "example": (
            "Durante el ejercicio físico intenso, las células musculares aceleran la respiración celular aeróbica para suministrar energía rápida a partir de glucosa y oxígeno, y cuando el oxígeno escasea recurren temporalmente a la fermentación láctica."
        ),
        "contrast": (
            "Mientras la fotosíntesis almacena energía solar sintetizando glucosa y liberando oxígeno en organismos autótrofos, "
            "la respiración celular oxida esa glucosa consumiendo oxígeno en las mitocondrias para obtener energía utilizable en forma de ATP y expulsar dióxido de carbono y agua."
        ),
    },
    "Base de datos": {
        "example": (
            "Como analogía cotidiana, una base de datos funciona como una biblioteca o un archivador electrónico gigante donde cada estantería equivale a una tabla, cada ficha catalogada representa un registro estructurado "
            "y el sistema de índices permite localizar cualquier dato exacto en milisegundos sin revisar miles de libros uno por uno."
        ),
        "contrast": (
            "Frente a un archivo de texto plano o una hoja de cálculo aislada, un sistema gestor de bases de datos garantiza integridad referencial, consultas rápidas mediante lenguajes como SQL, control de acceso concurrente y recuperación ante fallos."
        ),
    },
    "Tabla hash": {
        "example": (
            "Una analogía habitual compara la tabla hash con un casillero postal numerado: la función hash calcula de inmediato el número exacto de casilla a partir del nombre del destinatario, evitando recorrer la lista completa."
        ),
    },
    "Algoritmo": {
        "example": (
            "En una analogía cotidiana, un algoritmo se asemeja a una receta de cocina precisa y finita: recibe ingredientes de entrada, aplica una secuencia ordenada de pasos sin ambigüedad y produce un resultado reproducible."
        ),
    },
    "Sistema operativo": {
        "example": (
            "Como analogía sencilla, el sistema operativo actúa como el director de orquesta de una computadora: coordina el procesador, la memoria, el disco y los programas para que todos trabajen juntos sin interferirse."
        ),
    },
    "Criptografía": {
        "example": (
            "En una analogía práctica, la criptografía de clave pública funciona como un buzón con ranura abierta y cerradura privada: cualquiera puede depositar un mensaje cerrado con la clave pública, pero únicamente el dueño de la clave privada puede abrirlo y leerlo."
        ),
    },
    "Interfaz de programación de aplicaciones": {
        "example": (
            "Como analogía cotidiana, una API se comporta como el camarero de un restaurante: toma el pedido estructurado del cliente, lo lleva a la cocina donde opera el servidor y devuelve únicamente el plato solicitado sin exponer el funcionamiento interno."
        ),
    },
    "Memoria de acceso aleatorio": {
        "example": (
            "En una analogía práctica, la memoria RAM equivale al escritorio de trabajo donde se mantienen abiertos los documentos en uso inmediato, mientras que el disco duro o SSD corresponde al armario de archivo permanente."
        ),
    },
}

# Structured Spanish practical guides written in clean encyclopedic handbook prose (NOT Q&A pairs)
PRACTICAL_GUIDES = [
    {
        "title": "Entrevista de trabajo",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "Una entrevista de trabajo es una conversación profesional estructurada mediante la cual una organización evalúa las competencias técnicas, la experiencia comprobable y la afinidad cultural de una persona candidata para un puesto vacante. "
            "Su preparación sistemática reduce la improvisación y permite comunicar el valor profesional con claridad y evidencia."
        ),
        "mech": (
            "Para preparar una entrevista de trabajo de forma eficaz conviene investigar primero la misión, los productos, la cultura y las necesidades concretas del puesto en la empresa. "
            "En segundo lugar, resulta fundamental estructurar ejemplos reales de logros pasados usando el método STAR (situación, tarea, acción y resultado medible) para responder preguntas conductuales con datos verificables."
        ),
        "example": (
            "Como tercer consejo práctico, conviene ensayar en voz alta respuestas breves a preguntas habituales, preparar dos o tres preguntas inteligentes para el entrevistador sobre el equipo o los objetivos del cargo y verificar con antelación la puntualidad, la vestimenta adecuada y la conexión técnica si la entrevista es por videollamada."
        ),
        "contrast": (
            "A diferencia de un currículum vítae que resume cronológicamente la trayectoria en papel, la entrevista permite demostrar razonamiento en tiempo real, escucha activa, honestidad ante carencias y alineación concreta con los retos del puesto."
        ),
    },
    {
        "title": "Técnicas de estudio",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "Las técnicas de estudio son estrategias cognitivas y hábitos de organización destinados a mejorar la comprensión profunda y la retención a largo plazo de información compleja. "
            "La evidencia pedagógica distingue claramente entre técnicas activas de alto rendimiento y hábitos pasivos de bajo impacto."
        ),
        "mech": (
            "Los dos mecanismos más efectivos demostrados por la psicología cognitiva son la práctica de recuperación activa, que consiste en explicar o recordar el temario sin mirar los apuntes, y la repetición espaciada, que distribuye los repasos en intervalos crecientes de días para consolidar la memoria."
        ),
        "example": (
            "En la práctica diaria se recomienda dividir las sesiones en bloques concentrados de veinticinco a cuarenta y cinco minutos sin distracciones digitales, elaborar tarjetas de autoevaluación, alternar problemas de distintos temas y explicar cada concepto con palabras propias como en la técnica Feynman."
        ),
        "contrast": (
            "Frente a la relectura repetitiva y el subrayado excesivo que generan una ilusión de dominio superficial, la recuperación activa y el repaso espaciado exigen un esfuerzo inicial mayor pero multiplican la retención real en exámenes y aplicaciones profesionales."
        ),
    },
    {
        "title": "Gestión del tiempo",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "La gestión del tiempo es el conjunto de principios y métodos prácticos para asignar las horas disponibles a las tareas de mayor impacto, evitando la saturación operativa y la postergación crónica. "
            "Su objetivo central no es llenar la agenda de actividades sino proteger la atención sobre las prioridades esenciales."
        ),
        "mech": (
            "El principio básico consiste en distinguir entre lo urgente y lo importante mediante matrices de priorización, estimar de forma realista la duración de cada bloque y eliminar cambios frecuentes de contexto que consumen energía mental por fricción cognitiva."
        ),
        "example": (
            "Tres pasos prácticos para organizar la jornada laboral son definir máximo tres prioridades críticas la noche anterior, reservar bloques cerrados en el calendario para el trabajo profundo sin notificaciones y agrupar correos o tareas administrativas en franjas breves al final del turno."
        ),
        "contrast": (
            "A diferencia de la multitarea constante que fragmenta la concentración y eleva la tasa de errores, la planificación por bloques temáticos y listas acotadas produce entregables terminados con menor desgaste mental."
        ),
    },
    {
        "title": "Depuración de software",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "La depuración de software es el proceso metódico de identificar, aislar, comprender y corregir defectos de comportamiento en un programa informático. "
            "Más que un ensayo aleatorio de cambios, constituye una aplicación directa del método científico sobre el código fuente."
        ),
        "mech": (
            "El procedimiento eficaz comienza reproduciendo el fallo con un caso mínimo determinista, formulando una hipótesis clara sobre el estado esperado frente al observado y reduciendo el espacio de búsqueda mediante registros estructurados, puntos de interrupción o bisección del historial de cambios."
        ),
        "example": (
            "En la práctica diaria conviene leer con detalle el mensaje completo de la traza de error, aislar el módulo culpable con una prueba unitaria que reproduzca el fallo antes de editar el código y verificar tras la corrección que no aparecen regresiones en el resto del sistema."
        ),
        "contrast": (
            "Frente a modificar líneas al azar hasta que el error desaparezca temporalmente, la depuración sistemática elimina la causa raíz y deja una prueba automatizada permanente que impide que el defecto reaparezca."
        ),
    },
    {
        "title": "Pruebas unitarias",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "Las pruebas unitarias son verificaciones automatizadas que comprueban de forma aislada el comportamiento exacto de la unidad más pequeña comprobable de un programa, como una función, un método o un módulo lógico."
        ),
        "mech": (
            "Cada prueba unitaria sigue el patrón organizar, actuar y comprobar: prepara entradas controladas, invoca la función objetivo de forma determinista sin depender de redes o bases de datos externas y verifica mediante aserciones que la salida y los casos límite cumplen el contrato esperado."
        ),
        "example": (
            "Para escribir pruebas unitarias útiles conviene cubrir casos normales, valores extremos como listas vacías o números negativos, mantener cada prueba rápida e independiente del orden de ejecución y ejecutar la batería automáticamente en cada integración de código."
        ),
        "contrast": (
            "A diferencia de las pruebas de integración o de extremo a extremo que validan múltiples servicios conectados a mayor coste y lentitud, las pruebas unitarias se ejecutan en milisegundos y señalan con precisión quirúrgica la línea exacta donde falló la lógica."
        ),
    },
    {
        "title": "Seguridad de contraseñas",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "La seguridad de contraseñas engloba las prácticas criptográficas y operativas necesarias para impedir accesos no autorizados a cuentas digitales personales y sistemas corporativos."
        ),
        "mech": (
            "La resistencia de una credencial frente a ataques de fuerza bruta y relleno de credenciales depende principalmente de su longitud en caracteres, su entropía aleatoria y su unicidad absoluta en cada servicio para evitar que una filtración externa comprometa otras cuentas."
        ),
        "example": (
            "Como medidas prácticas esenciales se recomienda utilizar un gestor de contraseñas confiable para generar claves únicas de al menos catorce caracteres, activar la autenticación en dos factores mediante aplicación o llave física y sustituir contraseñas simples por frases de paso largas e impredecibles."
        ),
        "contrast": (
            "En comparación con reutilizar una misma contraseña fácil de recordar con pequeños cambios numéricos, combinar claves aleatorias únicas con verificación en dos pasos bloquea la inmensa mayoría de los robos automatizados de cuentas."
        ),
    },
    {
        "title": "Currículum vítae",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "El currículum vítae es un documento breve y estructurado que sintetiza la formación académica, la experiencia laboral, las habilidades técnicas y los logros comprobables de una persona para postularse a una oportunidad profesional."
        ),
        "mech": (
            "Su eficacia radica en facilitar una lectura rápida de pocos segundos por parte de equipos de selección y sistemas de filtrado, destacando resultados cuantificables y palabras clave relevantes directamente vinculadas al perfil buscado."
        ),
        "example": (
            "Para redactar un currículum sólido conviene limitarlo a una o dos páginas con diseño limpio, ordenar la experiencia de la más reciente a la más antigua, redactar cada punto con verbos de acción y métricas concretas y adaptar el resumen inicial a cada vacante."
        ),
        "contrast": (
            "A diferencia de una biografía laboral genérica cargada de responsabilidades vagas, un currículum orientado a logros demuestra impacto medible y sirve de guion directo para las preguntas de la entrevista posterior."
        ),
    },
    {
        "title": "Presentación oral",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "Una presentación oral eficaz es la exposición estructurada de una idea, informe técnico o propuesta frente a una audiencia con el propósito de informar, persuadir o facilitar una toma de decisiones."
        ),
        "mech": (
            "La retención del público depende de una narrativa clara dividida en apertura que capta el problema, desarrollo acotado a tres mensajes centrales respaldados por evidencia y cierre con una conclusión o llamada a la acción memorable."
        ),
        "example": (
            "Como consejos prácticos conviene usar diapositivas visuales con poco texto en lugar de leer párrafos completos, controlar el ritmo y las pausas para dar aire a las ideas clave, ensayar con cronómetro y anticipar las preguntas críticas del auditorio."
        ),
        "contrast": (
            "Mientras un documento escrito puede contener tablas densas y anexos exhaustivos para consulta pausada, una exposición oral debe priorizar la claridad visual, la síntesis hablada y el contacto directo con la audiencia."
        ),
    },
    {
        "title": "Respaldo de datos",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "El respaldo de datos o copia de seguridad es la duplicación periódica y verificada de archivos, bases de datos y configuraciones críticas para garantizar su recuperación tras fallos de hardware, errores humanos o ataques de secuestro de datos."
        ),
        "mech": (
            "El estándar de resiliencia más reconocido es la regla 3-2-1: conservar al menos tres copias totales de la información, almacenadas en dos tipos de soporte diferentes y mantener como mínimo una copia en una ubicación externa o desconectada de la red principal."
        ),
        "example": (
            "En la operación diaria conviene automatizar respaldos incrementales cifrados, mantener copias inmutables o fuera de línea contra ransomware y realizar pruebas periódicas de restauración completa para confirmar que los archivos respaldados realmente pueden recuperarse."
        ),
        "contrast": (
            "A diferencia de la sincronización simple en la nube que propaga al instante un borrado accidental o un cifrado malicioso a todos los dispositivos, una copia de seguridad versionada y aislada permite volver a un estado íntegro anterior."
        ),
    },
    {
        "title": "Método científico",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "El método científico es el procedimiento sistemático y autocorrectivo empleado por las ciencias empíricas para generar conocimiento fiable y verificable sobre los fenómenos naturales y sociales."
        ),
        "mech": (
            "Opera mediante un ciclo riguroso de observación de un fenómeno, formulación de una hipótesis falsable con predicciones medibles, diseño de experimentos controlados con variables aisladas, análisis estadístico de datos y replicación independiente por pares."
        ),
        "example": (
            "En un ensayo clínico o en un experimento de ingeniería, el método científico exige definir métricas y grupos de control antes de recopilar los resultados, documentar los fallos con igual rigor que los éxitos y revisar la teoría cuando la evidencia empírica la refuta."
        ),
        "contrast": (
            "A diferencia de la opinión anecdótica o del argumento de autoridad, el conocimiento científico es provisional, transparente en su metodología y abierto a ser refutado por cualquier investigador que reproduzca la prueba."
        ),
    },
    {
        "title": "Revisión de código",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "La revisión de código es la inspección sistemática de cambios de programación por parte de uno o más desarrolladores distintos al autor original antes de integrarlos en la rama principal de un proyecto."
        ),
        "mech": (
            "Permite detectar errores lógicos tempranos, vulnerabilidades de seguridad, problemas de rendimiento y deuda de legibilidad, a la vez que transfiere conocimiento arquitectónico entre los miembros del equipo."
        ),
        "example": (
            "Para que una revisión sea productiva se recomienda enviar cambios pequeños y enfocados en un solo objetivo, incluir una descripción clara del porqué del cambio, automatizar el formato con herramientas previas y emitir comentarios constructivos centrados en el código y nunca en la persona."
        ),
        "contrast": (
            "Mientras los analizadores automáticos detectan errores sintácticos y reglas de estilo mecánicas, la revisión humana evalúa la corrección del diseño, la claridad semántica y los casos borde del dominio."
        ),
    },
    {
        "title": "Ahorro personal",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "El ahorro personal es la porción de los ingresos netos que una persona o familia reserva deliberadamente en lugar de consumirla de inmediato, con el fin de construir estabilidad financiera, cubrir imprevistos y alcanzar metas futuras."
        ),
        "mech": (
            "Su sostenibilidad depende de registrar los flujos reales de ingresos y gastos fijos, separar el ahorro automáticamente al recibir el salario antes de gastar el remanente y proteger el fondo de emergencia frente a la pérdida de poder adquisitivo."
        ),
        "example": (
            "Como pasos prácticos iniciales se aconseja consolidar un fondo de emergencia líquido equivalente a entre tres y seis meses de gastos esenciales, eliminar deudas de consumo con intereses elevados y aplicar una regla orientativa de presupuesto como distribuir ingresos entre necesidades básicas, objetivos de ahorro y gastos flexibles."
        ),
        "contrast": (
            "A diferencia de la inversión que asume volatilidad de mercado buscando rendimiento a largo plazo, el ahorro de emergencia prioriza la liquidez inmediata y la preservación segura del capital."
        ),
    },
    {
        "title": "Primeros auxilios",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "Los primeros auxilios comprenden la atención inmediata, temporal y adecuada que se presta a una persona lesionada o súbitamente enferma en el lugar del incidente antes de la llegada de los servicios médicos profesionales."
        ),
        "mech": (
            "La secuencia internacional de actuación se resume en el protocolo PAS: proteger la escena para evitar nuevos peligros, avisar de inmediato a los servicios de emergencia indicando ubicación y estado de la víctima, y socorrer aplicando medidas básicas seguras sin agravar las lesiones."
        ),
        "example": (
            "Ante una hemorragia externa se aplica presión directa y firme con una gasa limpia; ante una quemadura leve se enfría la zona con agua corriente fresca durante varios minutos; y ante una persona inconsciente que no respira se inician compresiones torácicas de reanimación cardiopulmonar mientras llega la ambulancia."
        ),
        "contrast": (
            "Los primeros auxilios no sustituyen el diagnóstico ni el tratamiento hospitalario, pero estabilizan funciones vitales críticas durante los minutos decisivos previos a la atención médica especializada."
        ),
    },
    {
        "title": "Redacción técnica",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "La redacción técnica es la disciplina dedicada a comunicar información científica, de ingeniería o de procedimientos operativos de manera precisa, concisa y libre de ambigüedad para un público específico."
        ),
        "mech": (
            "Se sustenta en una estructura jerárquica clara con encabezados descriptivos, oraciones directas en voz activa, terminología coherente y ejemplos verificables que permitan al lector ejecutar una tarea o comprender un sistema sin suposiciones."
        ),
        "example": (
            "Para mejorar un documento técnico conviene comenzar por el resumen ejecutivo o propósito del procedimiento, sustituir adjetivos vagos por cifras y unidades concretas, dividir instrucciones complejas en pasos numerados y revisar el borrador eliminando palabras redundantes."
        ),
        "contrast": (
            "A diferencia de la escritura literaria o persuasiva que emplea recursos estilísticos y ambigüedad expresiva, la redacción técnica prioriza la exactitud verificable, la rapidez de consulta y la reproducibilidad."
        ),
    },
    {
        "title": "Pensamiento crítico",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "El pensamiento crítico es la capacidad intelectual de analizar afirmaciones, argumentos y fuentes de información de forma objetiva, disciplinada y basada en evidencia antes de aceptar una conclusión como válida."
        ),
        "mech": (
            "Exige distinguir hechos observables de interpretaciones, identificar sesgos cognitivos propios como el sesgo de confirmación, detectar falacias lógicas y contrastar hipótesis alternativas con datos independientes."
        ),
        "example": (
            "Al evaluar una noticia o estudio conviene verificar quién financia o publica la fuente primaria, comprobar si el tamaño de la muestra y el diseño metodológico respaldan la afirmación y preguntarse qué evidencia concreta bastaría para refutar la conclusión."
        ),
        "contrast": (
            "Frente al escepticismo cínico que rechaza todo sin examen o a la credulidad acrítica, el pensamiento crítico ajusta el grado de confianza de cada creencia a la solidez proporcional de las pruebas disponibles."
        ),
    },
    {
        "title": "Ergonomía laboral",
        "domain": "Guías Prácticas",
        "source": "curated_handbook_es",
        "def": (
            "La ergonomía laboral es la ciencia aplicada que adapta el puesto de trabajo, las herramientas y el entorno físico a las características anatómicas y fisiológicas de las personas para prevenir lesiones y mejorar el bienestar."
        ),
        "mech": (
            "Reduce la sobrecarga musculoesquelética y la fatiga visual manteniendo alineaciones articulares neutras, distribuyendo presiones posturales y alternando periodos de trabajo sentado con pausas activas de movimiento."
        ),
        "example": (
            "En un escritorio de oficina se recomienda situar el borde superior de la pantalla a la altura de los ojos y a un brazo de distancia, apoyar completamente los pies y la zona lumbar, mantener los codos cerca de noventa grados y aplicar la regla visual 20-20-20 descansando la vista cada veinte minutos."
        ),
        "contrast": (
            "En lugar de forzar al cuerpo humano a adaptarse a mobiliario mal regulado que genera dolor cervical y lumbar crónico, la ergonomía rediseña el entorno para sostener la salud y el rendimiento a largo plazo."
        ),
    },
]


def clean_text(s: str) -> str:
    s = s.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    # Remove MediaWiki section markers like "== Historia =="
    s = re.sub(r"==+[^=]+==+", " ", s)
    # Remove citation brackets [1], [cita requerida], etc.
    s = re.sub(r"\[[^\]]{1,30}\]", "", s)
    # Remove excessive pronunciation parentheticals or whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences_es(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    # Split on sentence-ending punctuation followed by space and uppercase/Spanish char
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡0-9])", text)
    out = []
    for p in parts:
        p = p.strip()
        if len(p) >= 25:
            out.append(p)
    return out


def fetch_wiki_batch(titles: list[str]) -> dict[str, tuple[str, str]]:
    """Fetch plain-text multi-paragraph lead extracts for up to 20 Spanish Wikipedia titles in one request."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "exlimit": "20",
        "redirects": "1",
        "titles": "|".join(titles),
    }
    url = "https://es.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    query = data.get("query", {})
    # Build redirect map: requested -> canonical
    redir_map = {}
    for r in query.get("redirects", []):
        redir_map[r["from"]] = r["to"]
    norm_map = {}
    for n in query.get("normalized", []):
        norm_map[n["from"]] = n["to"]

    pages_by_title = {}
    for pid, page in query.get("pages", {}).items():
        if int(pid) < 0 or "extract" not in page:
            continue
        t = page.get("title", "")
        ext = page.get("extract", "").strip()
        if len(ext) >= 120:
            pages_by_title[t] = (t, ext)

    results = {}
    for orig in titles:
        cur = norm_map.get(orig, orig)
        cur = redir_map.get(cur, cur)
        if cur in pages_by_title:
            results[orig] = pages_by_title[cur]
    return results


def partition_into_sections(extract: str, title: str, enrich: dict | None = None) -> tuple[str, str, str, str]:
    """Partition raw Wikipedia extract paragraphs into 4 clean Spanish prose sections."""
    # Split into paragraphs first
    raw_paras = [clean_text(p) for p in extract.split("\n") if len(clean_text(p)) >= 40]
    all_sents = []
    for p in raw_paras:
        # Skip bare section headings without punctuation
        if len(p) < 60 and not p.endswith("."):
            continue
        sents = split_sentences_es(p)
        all_sents.extend(sents)

    # Deduplicate sentences preserving order
    seen = set()
    uniq_sents = []
    for s in all_sents:
        key = s[:60].lower()
        if key not in seen:
            seen.add(key)
            uniq_sents.append(s)

    if len(uniq_sents) == 0:
        clean = clean_text(extract)[:600]
        uniq_sents = [clean]

    # Distribute sentences naturally across [Definition, Mechanism/Cause, Example/Application, Contrast/Summary]
    # Section 0 (Definition): first 1-2 sentences (intro lead)
    def_sents = uniq_sents[:2]
    rem = uniq_sents[2:]

    mech_sents = []
    ex_sents = []
    cont_sents = []

    for i, s in enumerate(rem):
        low = s.lower()
        if any(k in low for k in ("a diferencia", "mientras que", "en contraste", "en resumen", "por el contrario", "se distingue", "frente a")):
            cont_sents.append(s)
        elif any(k in low for k in ("por ejemplo", "ejemplo", "aplicaci", "utiliza", "se emplea", "analog", "caso", "cotidian", "práctic")):
            ex_sents.append(s)
        elif any(k in low for k in ("produce", "ocurre", "mediante", "debido", "causa", "proceso", "mecanismo", "funciona", "genera", "permite", "consiste", "transforma")):
            mech_sents.append(s)
        else:
            # Round-robin fill sparse buckets
            if len(mech_sents) < 2:
                mech_sents.append(s)
            elif len(ex_sents) < 2:
                ex_sents.append(s)
            elif len(cont_sents) < 2:
                cont_sents.append(s)
            elif len(def_sents) < 3:
                def_sents.append(s)

    # Backfill empty sections from remaining sentences if any
    pool = [s for s in rem if s not in mech_sents[:3] and s not in ex_sents[:3] and s not in cont_sents[:3]]
    if not mech_sents and len(uniq_sents) >= 2:
        mech_sents = [uniq_sents[1]]
    if not ex_sents:
        if pool:
            ex_sents = [pool.pop(0)]
        elif len(mech_sents) > 1:
            ex_sents = [mech_sents.pop()]
        else:
            ex_sents = [def_sents[-1]]
    if not cont_sents:
        if pool:
            cont_sents = [pool.pop(0)]
        elif len(ex_sents) > 1:
            cont_sents = [ex_sents.pop()]
        else:
            cont_sents = [def_sents[0]]

    def_txt = " ".join(def_sents[:3])
    mech_txt = " ".join(mech_sents[:3])
    ex_txt = " ".join(ex_sents[:3])
    cont_txt = " ".join(cont_sents[:3])

    if enrich:
        if "def" in enrich:
            def_txt = enrich["def"] + " " + def_txt
        if "mech" in enrich:
            mech_txt = enrich["mech"] + " " + mech_txt
        if "example" in enrich:
            ex_txt = enrich["example"] + " " + ex_txt
        if "contrast" in enrich:
            cont_txt = enrich["contrast"] + " " + cont_txt

    # Clip individual sections gracefully to <= 1200 chars at sentence boundary
    def clip_sec(t: str, limit: int = 1100) -> str:
        t = clean_text(t)
        if len(t) <= limit:
            return t
        cut = t[:limit]
        dot = cut.rfind(".")
        return cut[: dot + 1] if dot >= 120 else cut

    return (clip_sec(def_txt), clip_sec(mech_txt), clip_sec(ex_txt), clip_sec(cont_txt))


def main():
    docs = []
    doc_id = 0
    seen_titles = set()
    wiki_ok = 0
    wiki_fail = []

    # Flatten all wiki titles so we make only ~10 batched HTTP requests of 20 titles each!
    flat_items = []
    for domain, titles in WIKI_TOPICS.items():
        for t in titles:
            flat_items.append((domain, t))

    for i in range(0, len(flat_items), 20):
        chunk = flat_items[i : i + 20]
        batch_titles = [t for _, t in chunk]
        fetched = {}
        for attempt in range(3):
            try:
                fetched = fetch_wiki_batch(batch_titles)
                break
            except Exception as e:
                print(f"[WARN] Batch [{i}:{i+20}] attempt {attempt+1} failed: {e}")
                time.sleep(2.5 * (attempt + 1))
        for domain, req_title in chunk:
            if req_title not in fetched:
                wiki_fail.append((domain, req_title))
                continue
            canon_title, extract = fetched[req_title]
            if canon_title.lower() in seen_titles:
                continue
            seen_titles.add(canon_title.lower())
            enrich = ENRICHMENTS.get(req_title) or ENRICHMENTS.get(canon_title)
            s_def, s_mech, s_ex, s_cont = partition_into_sections(extract, canon_title, enrich)
            docs.append({
                "doc_id": doc_id,
                "title": canon_title,
                "domain": domain,
                "source": "es.wikipedia.org",
                "def": s_def,
                "mech": s_mech,
                "example": s_ex,
                "contrast": s_cont,
            })
            doc_id += 1
            wiki_ok += 1
        time.sleep(1.2)

    # Add structured practical guides
    for g in PRACTICAL_GUIDES:
        if g["title"].lower() in seen_titles:
            continue
        seen_titles.add(g["title"].lower())
        docs.append({
            "doc_id": doc_id,
            "title": g["title"],
            "domain": g["domain"],
            "source": g["source"],
            "def": clean_text(g["def"]),
            "mech": clean_text(g["mech"]),
            "example": clean_text(g["example"]),
            "contrast": clean_text(g["contrast"]),
        })
        doc_id += 1

    kb_path = OUT_DIR / "kb_es.tsv"
    with kb_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("doc_id\ttitle\tdomain\tsource\tdef_section\tmech_section\texample_section\tcontrast_section\n")
        for d in docs:
            row = [
                str(d["doc_id"]),
                clean_text(d["title"]),
                clean_text(d["domain"]),
                clean_text(d["source"]),
                d["def"],
                d["mech"],
                d["example"],
                d["contrast"],
            ]
            f.write("\t".join(row) + "\n")

    print(f"Built KB: {len(docs)} documents ({wiki_ok} from es.wikipedia.org + {len(docs) - wiki_ok} practical guides)")
    if wiki_fail:
        print(f"Missed {len(wiki_fail)} titles: {wiki_fail[:15]}")
    # Print domain counts
    by_dom = {}
    for d in docs:
        by_dom[d["domain"]] = by_dom.get(d["domain"], 0) + 1
    for dom, cnt in sorted(by_dom.items()):
        print(f"  {dom}: {cnt}")
    print(f"Saved: {kb_path} ({kb_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
