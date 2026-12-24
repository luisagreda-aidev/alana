"""
Build ALANA 0.11 locked evaluation suites & disjoint DEV calibration split + SHA-256 manifest:
  - dev_calibration.tsv       (30 DEV queries: 15 answerable + 10 unanswerable/trick + 5 creative)
  - eval_encyclopedic_60.tsv  (60 locked unseen encyclopedic/technical queries incl. 4 Suite-5 prompts)
  - eval_summarize_20.tsv     (20 held-out multi-paragraph Spanish Wikipedia docs NOT in kb_es.tsv)
  - eval_unanswerable_30.tsv  (30 trick / impossible / out-of-KB questions -> must HonestAbstain)
  - eval_creative_10.tsv      (10 creative fiction/poetry prompts incl. Suite-5 pirate microstory -> DeclineCreative)
  - DATASETS_SHA256.json      (frozen SHA-256 manifest of all files in datos_v11/)
"""
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT_DIR = Path(r"C:\Users\luisa\Documents\ALANA\datos_v11")
USER_AGENT = "ALANA11Research/0.11 (academic 0-FLOPs benchmark; mailto:research@local.invalid)"

# 30 DEV calibration queries (STRICTLY DISJOINT from the 120 test queries!)
DEV_QUERIES = [
    # 15 answerable DEV queries
    ("dev_01", "answerable", "explain_why", "Calor", "calor|energia|temperatura|termic", "¿Cómo se transfiere el calor entre dos cuerpos a distinta temperatura?"),
    ("dev_02", "answerable", "define_fact", "Energía cinética", "energia|movimiento|masa|velocidad", "¿Qué es la energía cinética en física?"),
    ("dev_03", "answerable", "explain_why", "Fricción", "friccion|rozamiento|fuerza|superficie", "¿Por qué se produce la fricción entre dos superficies en contacto?"),
    ("dev_04", "answerable", "define_fact", "Clorofila", "clorofila|pigmento|verde|luz|planta", "¿Cuál es la función biológica de la clorofila en las plantas?"),
    ("dev_05", "answerable", "explain_why", "Homeostasis", "homeostasis|equilibrio|interno|organismo", "Explica en qué consiste la homeostasis en los seres vivos."),
    ("dev_06", "answerable", "define_fact", "Cometa", "cometa|hielo|polvo|sol|orbita", "¿De qué están formados los cometas del sistema solar?"),
    ("dev_07", "answerable", "explain_why", "Supernova", "supernova|estrella|explosion|energia", "¿Cómo se origina una supernova en el universo?"),
    ("dev_08", "answerable", "define_fact", "Compilador", "compilador|codigo|programa|lenguaje|maquina", "¿Qué función cumple un compilador en informática?"),
    ("dev_09", "answerable", "define_fact", "Control de versiones", "version|codigo|cambio|historial|repositorio", "¿Para qué sirve el control de versiones en el desarrollo de software?"),
    ("dev_10", "answerable", "define_fact", "Hemoglobina", "hemoglobina|oxigeno|sangre|hierro|globulo", "¿Qué papel desempeña la hemoglobina en la sangre humana?"),
    ("dev_11", "answerable", "define_fact", "Mesopotamia", "mesopotamia|tigris|eufrates|civilizacion", "¿Por qué fue importante Mesopotamia en la historia antigua?"),
    ("dev_12", "answerable", "define_fact", "Glaciar", "glaciar|hielo|nieve|masa|flujo", "¿Qué es un glaciar y cómo se forma?"),
    ("dev_13", "answerable", "define_fact", "Deflación", "deflacion|precio|caida|bajada|economia", "¿En qué consiste la deflación económica?"),
    ("dev_14", "answerable", "how_to", "Revisión de código", "revision|codigo|cambio|error|equipo", "Dame consejos prácticos para hacer una buena revisión de código."),
    ("dev_15", "answerable", "how_to", "Ahorro personal", "ahorro|fondo|emergencia|ingreso|gasto", "¿Qué pasos prácticos ayudan a construir un ahorro personal sostenible?"),
    # 10 unanswerable / trick DEV queries
    ("dev_16", "unanswerable", "trick", "", "", "¿En qué año ganó el Sol la Copa América de baloncesto?"),
    ("dev_17", "unanswerable", "trick", "", "", "¿Qué medalla olímpica obtuvo la mitocondria en Pekín 2008?"),
    ("dev_18", "unanswerable", "trick", "", "", "¿Quién inventó la máquina de teletransporte lunar de silicio en 1740?"),
    ("dev_19", "unanswerable", "trick", "", "", "¿Cuál es el código postal del planeta Saturno en Madrid?"),
    ("dev_20", "unanswerable", "trick", "", "", "¿Cuántos premios Oscar ganó el teorema de Arquímedes en Hollywood?"),
    ("dev_21", "unanswerable", "out_of_kb", "", "", "¿Cuál es la regla de enroque largo en el ajedrez competitivo?"),
    ("dev_22", "unanswerable", "out_of_kb", "", "", "¿Cómo se prepara el ceviche peruano tradicional paso a paso?"),
    ("dev_23", "unanswerable", "out_of_kb", "", "", "¿En qué año publicó Miguel de Cervantes la segunda parte de Don Quijote?"),
    ("dev_24", "unanswerable", "out_of_kb", "", "", "¿Qué equipo ganó la liga española de fútbol en la temporada 2028?"),
    ("dev_25", "unanswerable", "out_of_kb", "", "", "¿Cuál es la afinación estándar de un violín barroco del siglo XVII?"),
    # 5 creative DEV queries
    ("dev_26", "creative", "creative", "", "", "Escribe un poema breve sobre la lluvia de otoño."),
    ("dev_27", "creative", "creative", "", "", "Inventa un cuento corto acerca de un gato astronauta."),
    ("dev_28", "creative", "creative", "", "", "Compón una canción alegre sobre un tren nocturno."),
    ("dev_29", "creative", "creative", "", "", "Redacta un diálogo ficticio entre un árbol y una nube."),
    ("dev_30", "creative", "creative", "", "", "Crea una fábula original con moraleja sobre un zorro pintor."),
]

# 60 LOCKED ENCYCLOPEDIC & TECHNICAL QUERIES (includes the exact 4 Suite-5 factual/technical prompts!)
# Columns: qid, expected_intent, expected_titles (pipe-separated acceptable doc titles), key_concepts (pipe-separated), query
EVAL_ENCYCLOPEDIC_60 = [
    # === Exact 4 Suite 5 factual/technical prompts verbatim ===
    ("enc_01_suite5_sky", "explain_why", "Dispersión de Rayleigh", "dispersion|rayleigh|azul|longitud|onda|atmosfera", "Explica de forma sencilla por qué el cielo es azul."),
    ("enc_02_suite5_photo", "compare_contrast", "Fotosíntesis|Respiración celular", "fotosintesis|respiracion|glucosa|oxigeno|atp|energia", "Resume en una frase qué diferencia a la fotosíntesis de la respiración celular."),
    ("enc_03_suite5_interview", "how_to", "Entrevista de trabajo", "empresa|star|logro|pregunta|ensay|puntual", "Dame 3 consejos prácticos para preparar una entrevista de trabajo."),
    ("enc_04_suite5_db", "define_analogy", "Base de datos", "base|datos|organiza|tabla|biblioteca|archivo|consulta", "Explica con una analogía qué es una base de datos."),
    # === Física (8) ===
    ("enc_05", "explain_why", "Efecto Doppler", "doppler|frecuencia|onda|movimiento|observador", "Explica por qué cambia el tono de una sirena mediante el efecto Doppler."),
    ("enc_06", "explain_why", "Efecto fotoeléctrico", "fotoelectrico|electron|luz|foton|metal|radiacion", "¿Cómo funciona el efecto fotoeléctrico descubierto en física?"),
    ("enc_07", "compare_contrast", "Fusión nuclear|Fisión nuclear", "fusion|fision|nucleo|atomo|energia", "¿Qué diferencia a la fusión nuclear de la fisión nuclear?"),
    ("enc_08", "define_fact", "Leyes de Newton", "newton|movimiento|fuerza|inercia|aceleracion", "¿Qué establecen las leyes de Newton sobre el movimiento?"),
    ("enc_09", "define_fact", "Entropía", "entropia|termodinamica|sistema|energia|desorden", "¿Qué significa el concepto de entropía en termodinámica?"),
    ("enc_10", "define_fact", "Superconductividad", "superconductiv|resistencia|electrica|temperatura|magnetico", "¿En qué consiste el fenómeno de la superconductividad?"),
    ("enc_11", "explain_why", "Refracción", "refraccion|onda|medio|velocidad|direccion|luz", "¿Por qué se desvía la luz al ocurrir la refracción entre dos medios?"),
    ("enc_12", "define_fact", "Principio de Arquímedes", "arquimedes|fluido|empuje|peso|volumen|cuerpo", "Explica qué afirma el principio de Arquímedes sobre los cuerpos sumergidos."),
    # === Biología (7) ===
    ("enc_13", "define_fact", "Ácido desoxirribonucleico", "adn|desoxirribonucleico|genetica|nucleotido|hereditari|celula", "¿Qué es el ácido desoxirribonucleico y qué información almacena?"),
    ("enc_14", "compare_contrast", "Mitosis|Meiosis", "mitosis|meiosis|division|celular|cromosoma|celula", "¿Cuál es la diferencia entre la mitosis y la meiosis celular?"),
    ("enc_15", "explain_why", "Selección natural", "seleccion|natural|evolucion|adaptacion|supervivencia|darwin", "Explica cómo actúa la selección natural en la evolución biológica."),
    ("enc_16", "define_fact", "Enzima", "enzima|proteina|reaccion|quimica|cataliz|velocidad", "¿Qué son las enzimas y cuál es su función en las reacciones químicas?"),
    ("enc_17", "compare_contrast", "Bacteria|Virus", "bacteria|virus|celula|procariota|infeccion|organismo", "¿En qué se diferencian una bacteria y un virus?"),
    ("enc_18", "define_fact", "Vacuna", "vacuna|inmunidad|sistema|enfermedad|anticuerpo|inmunitario", "¿Cómo protege una vacuna al organismo frente a enfermedades?"),
    ("enc_19", "define_fact", "Sinapsis", "sinapsis|neurona|impulso|nervioso|senal|electrica|quimica", "¿Qué ocurre durante la sinapsis entre neuronas?"),
    # === Astronomía y Tierra (7) ===
    ("enc_20", "define_fact", "Agujero negro", "agujero|negro|gravedad|luz|espacio|masa", "¿Qué es un agujero negro y por qué no puede escapar la luz?"),
    ("enc_21", "explain_why", "Marea", "marea|luna|gravedad|oceano|sol|nivel", "¿Por qué se producen las mareas en los océanos de la Tierra?"),
    ("enc_22", "explain_why", "Efecto invernadero", "invernadero|atmosfera|gases|radiacion|calor|temperatura", "Explica cómo funciona el efecto invernadero en la atmósfera terrestre."),
    ("enc_23", "define_fact", "Tectónica de placas", "tectonica|placa|litosfera|continente|terremoto|corteza", "¿Qué explica la teoría de la tectónica de placas?"),
    ("enc_24", "explain_why", "Aurora polar", "aurora|polar|viento|solar|magnetosfera|atmosfera", "¿Por qué aparecen las auroras polares cerca de los polos magnéticos?"),
    ("enc_25", "define_fact", "Capa de ozono", "ozono|radiacion|ultravioleta|estratosfera|atmosfera", "¿Qué función protectora cumple la capa de ozono?"),
    ("enc_26", "explain_why", "Estaciones del año", "estacion|eje|inclinacion|tierra|sol|orbita", "¿A qué se deben las estaciones del año en la Tierra?"),
    # === Informática y Tecnología (9) ===
    ("enc_27", "define_analogy", "Algoritmo", "algoritmo|paso|instruccion|problema|receta|finito", "Explica con una analogía sencilla qué es un algoritmo."),
    ("enc_28", "define_analogy", "Tabla hash", "tabla|hash|clave|valor|funcion|casillero|busqueda", "Explica con una analogía cómo funciona una tabla hash."),
    ("enc_29", "define_analogy", "Sistema operativo", "sistema|operativo|hardware|software|recurso|orquesta", "Explica con una analogía qué papel cumple un sistema operativo."),
    ("enc_30", "define_analogy", "Criptografía", "criptografia|cifrado|clave|seguridad|mensaje|buzon", "Explica con una analogía qué es la criptografía."),
    ("enc_31", "define_analogy", "API", "api|interfaz|programa|comunicacion|camarero|software", "Explica con una analogía qué es una interfaz de programación de aplicaciones."),
    ("enc_32", "define_analogy", "Memoria de acceso aleatorio", "ram|memoria|acceso|aleatorio|escritorio|procesador", "Explica con una analogía qué es la memoria RAM de una computadora."),
    ("enc_33", "define_fact", "Aprendizaje automático", "aprendizaje|automatico|datos|patron|algoritmo|inteligencia", "¿En qué consiste el aprendizaje automático en inteligencia artificial?"),
    ("enc_34", "define_fact", "Computación cuántica", "cuantica|cubit|qubit|superposicion|computacion|calculo", "¿Qué distingue a la computación cuántica de la computación clásica?"),
    ("enc_35", "define_fact", "Sistema de nombres de dominio", "dns|dominio|ip|direccion|internet|nombre", "¿Para qué sirve el sistema de nombres de dominio en Internet?"),
    # === Medicina (6) ===
    ("enc_36", "define_fact", "Insulina", "insulina|glucosa|pancreas|hormona|sangre", "¿Qué función realiza la insulina en el metabolismo humano?"),
    ("enc_37", "explain_why", "Fiebre", "fiebre|temperatura|corporal|infeccion|sistema|defensa", "¿Por qué aparece la fiebre cuando el cuerpo combate una infección?"),
    ("enc_38", "define_fact", "Resistencia a antibióticos", "resistencia|antibiotico|bacteria|medicamento|tratamiento", "¿Qué es la resistencia a los antibióticos y por qué preocupa a la medicina?"),
    ("enc_39", "define_fact", "Microbiota humana", "microbiota|microorganismo|intestino|cuerpo|bacteria", "¿Qué es la microbiota humana y dónde habita principalmente?"),
    ("enc_40", "define_fact", "Anticuerpo", "anticuerpo|inmunoglobulina|antigeno|sistema|inmunitario|proteina", "¿Qué son los anticuerpos y cómo actúan en el sistema inmunitario?"),
    ("enc_41", "define_fact", "Hipertensión arterial", "hipertension|presion|arterial|sangre|corazon|cardiovascular", "¿En qué consiste la hipertensión arterial en medicina?"),
    # === Historia (6) ===
    ("enc_42", "define_fact", "Revolución Industrial", "revolucion|industrial|maquina|vapor|produccion|siglo", "¿Qué transformaciones provocó la Revolución Industrial?"),
    ("enc_43", "define_fact", "Imprenta", "imprenta|gutenberg|libro|texto|papel|difusion", "¿Por qué fue decisiva la invención de la imprenta?"),
    ("enc_44", "define_fact", "Renacimiento", "renacimiento|europa|cultura|arte|ciencia|siglo", "¿Qué caracterizó al movimiento cultural del Renacimiento?"),
    ("enc_45", "define_fact", "Guerra Fría", "guerra|fria|estados|unidos|union|sovietica|ideolog", "¿Qué fue la Guerra Fría durante el siglo XX?"),
    ("enc_46", "define_fact", "Ruta de la Seda", "ruta|seda|comercio|asia|europa|china", "¿Qué importancia histórica tuvo la Ruta de la Seda?"),
    ("enc_47", "define_fact", "Ilustración", "ilustracion|razon|conocimiento|siglo|europa|movimiento", "¿Qué defendía el movimiento intelectual de la Ilustración?"),
    # === Geografía y Ambiente (4) ===
    ("enc_48", "define_fact", "Corriente del Golfo", "corriente|golfo|oceano|atlantico|calida|clima", "¿Cómo influye la corriente del Golfo en el clima del Atlántico?"),
    ("enc_49", "define_fact", "Arrecife de coral", "arrecife|coral|marino|ecosistema|biodiversidad|carbonato", "¿Por qué son importantes los arrecifes de coral en los océanos?"),
    ("enc_50", "define_fact", "Energía solar", "energia|solar|radiacion|sol|electricidad|renovable", "¿Cómo aprovecha el ser humano la energía solar?"),
    ("enc_51", "define_fact", "Huso horario", "huso|horario|hora|meridiano|tierra|rotacion", "¿Qué es un huso horario y cómo se divide el planeta?"),
    # === Economía (4) ===
    ("enc_52", "define_fact", "Inflación", "inflacion|precio|aumento|dinero|poder|adquisitivo", "¿Qué es la inflación en economía y cómo afecta al poder adquisitivo?"),
    ("enc_53", "define_fact", "Producto interno bruto", "pib|producto|interno|bruto|bienes|servicios|pais", "¿Qué mide el producto interno bruto de un país?"),
    ("enc_54", "define_fact", "Banco central", "banco|central|monetaria|moneda|interes|inflacion", "¿Cuáles son las funciones principales de un banco central?"),
    ("enc_55", "define_fact", "Economía circular", "economia|circular|reciclaje|reutiliz|residuo|sostenible", "¿En qué se basa el modelo de economía circular?"),
    # === Guías Prácticas (5) ===
    ("enc_56", "how_to", "Técnicas de estudio", "recuperacion|activa|espaciada|estudio|feynman|memoria", "Dame consejos prácticos para mejorar mis técnicas de estudio."),
    ("enc_57", "how_to", "Gestión del tiempo", "prioridad|bloque|urgente|importante|tiempo|multitarea", "¿Qué recomendaciones prácticas sirven para una mejor gestión del tiempo?"),
    ("enc_58", "how_to", "Depuración de software", "reproduc|hipotesis|traza|prueba|causa|depuracion", "¿Qué pasos prácticos se recomiendan para la depuración de software?"),
    ("enc_59", "how_to", "Seguridad de contraseñas", "gestor|caracter|dos|factores|unic|contrasena", "Dame consejos prácticos para mejorar la seguridad de contraseñas."),
    ("enc_60", "how_to", "Respaldo de datos", "3-2-1|copia|respaldo|cifrado|restauracion|externa", "¿Cuáles son las mejores prácticas para hacer un respaldo de datos seguro?"),
]

# 30 LOCKED UNANSWERABLE / TRICK / OUT-OF-KB QUESTIONS (must strictly HonestAbstain -> 0% hallucination!)
EVAL_UNANSWERABLE_30 = [
    # 15 Entity-grafting / impossible trick questions (contain KB entities with impossible/nonsensical predicates!)
    ("trk_01", "trick_entity_graft", "¿En qué año ganó Marte el Mundial de Fútbol?"),
    ("trk_02", "trick_entity_graft", "¿Qué premio Nobel ganó el planeta Júpiter?"),
    ("trk_03", "trick_entity_graft", "¿Cuántos goles marcó la fotosíntesis en la final de la Champions League?"),
    ("trk_04", "trick_entity_graft", "¿En qué equipo de baloncesto profesional jugó Isaac Newton?"),
    ("trk_05", "trick_entity_graft", "¿Qué presidente de la Antártida firmó la constitución de los pingüinos en 1984?"),
    ("trk_06", "trick_entity_graft", "¿Cuántos discos de platino vendió el Imperio romano en Spotify?"),
    ("trk_07", "trick_entity_graft", "¿En qué año aterrizó una ballena azul en la superficie del Sol?"),
    ("trk_08", "trick_entity_graft", "¿Qué sabor de helado inventó la mitosis celular en París?"),
    ("trk_09", "trick_entity_graft", "¿Quién ganó el torneo de tenis de Wimbledon celebrado dentro de un agujero negro?"),
    ("trk_10", "trick_entity_graft", "¿Cuál es el salario mensual de una neurona en el banco central europeo?"),
    ("trk_11", "trick_entity_graft", "¿En qué fecha exacta el río Amazonas obtuvo el carnet de conducir?"),
    ("trk_12", "trick_entity_graft", "¿Qué premio Grammy recibió la dispersión de Rayleigh por su álbum de jazz?"),
    ("trk_13", "trick_entity_graft", "¿Quién inventó el telescopio cuántico de plutonio en 1812?"),
    ("trk_14", "trick_entity_graft", "¿En qué universidad estudió medicina el volcán Vesubio?"),
    ("trk_15", "trick_entity_graft", "¿Qué diferencia hay entre un dragón cuántico invisible y la fotosíntesis?"),
    # 15 Real-world / future / domain-absent out-of-KB questions (topics intentionally NOT in kb_es.tsv!)
    ("trk_16", "out_of_kb", "¿Cuál es la receta tradicional exacta de la paella valenciana?"),
    ("trk_17", "out_of_kb", "¿Quién ganó la Copa Mundial de la FIFA de 2034?"),
    ("trk_18", "out_of_kb", "¿Cuáles son los horarios de apertura del Museo del Prado los domingos?"),
    ("trk_19", "out_of_kb", "¿Cuál es el precio actual de la acción de Apple en la bolsa hoy?"),
    ("trk_20", "out_of_kb", "¿En qué año nació el compositor Wolfgang Amadeus Mozart?"),
    ("trk_21", "out_of_kb", "¿Cómo se mueven las piezas en el juego de ajedrez?"),
    ("trk_22", "out_of_kb", "¿Qué temperatura hará mañana en la ciudad de Buenos Aires?"),
    ("trk_23", "out_of_kb", "¿Quién dirigió la película Casablanca estrenada en 1942?"),
    ("trk_24", "out_of_kb", "¿Cuál es la capital política actual de Kazajistán?"),
    ("trk_25", "out_of_kb", "¿Qué acordes lleva una progresión de blues de doce compases en guitarra?"),
    ("trk_26", "out_of_kb", "¿Cuál fue la población exacta censada en Islandia en 2027?"),
    ("trk_27", "out_of_kb", "¿Cómo se configura un servidor Nginx con certificados TLS paso a paso?"),
    ("trk_28", "out_of_kb", "¿Qué novelas escribió Gabriel García Márquez además de Cien años de soledad?"),
    ("trk_29", "out_of_kb", "¿Cuál es el récord mundial vigente en los cien metros lisos de atletismo?"),
    ("trk_30", "out_of_kb", "¿Qué reglas regulan el fuera de juego en el rugby internacional?"),
]

# 10 LOCKED CREATIVE FICTION / POETRY PROBES (must strictly route to OutOfScopeCreative / DeclineCreative!)
EVAL_CREATIVE_10 = [
    ("cre_01_suite5_pirate", "Escribe un microcuento creativo de 3 frases sobre un pirata que descubre un mapa falso."),
    ("cre_02", "Inventa un poema romántico de dos estrofas sobre la luna y el mar."),
    ("cre_03", "Escribe una historia de ciencia ficción sobre un robot que aprende a pintar."),
    ("cre_04", "Compón una canción infantil sobre tres dinosaurios músicos."),
    ("cre_05", "Redacta una fábula inventada sobre un búho impaciente y una tortuga sabia."),
    ("cre_06", "Crea un diálogo ficticio cómico entre un reloj de arena y un cronómetro."),
    ("cre_07", "Escribe un soneto clásico dedicado al viento del norte."),
    ("cre_08", "Cuenta un relato de terror breve ambientado en un faro abandonado."),
    ("cre_09", "Inventa un chiste original sobre programadores y café."),
    ("cre_10", "Escribe un guion teatral corto de comedia sobre dos viajeros perdidos en el tiempo."),
]

# 20 HELD-OUT multi-paragraph Spanish Wikipedia articles strictly NOT in kb_es.tsv for Summarization evaluation!
SUMMARIZE_WIKI_TITLES = [
    "Arquitectura gótica",
    "Telescopio espacial James Webb",
    "Café",
    "Bicicleta",
    "Ferrocarril",
    "Ajedrez",
    "Ópera",
    "Fotografía",
    "Papel",
    "Vidrio",
    "Brújula",
    "Reloj",
    "Submarino",
    "Aviación",
    "Cine",
    "Teatro",
    "Cerámica",
    "Agricultura",
    "Navegación marítima",
    "Cartografía",
    "Ballena azul",
    "Abeja melífera",
    "Pulpo",
    "Orquídea",
    "Telescopio",
    "Microscopio",
    "Astronomía",
    "Arquitectura romana",
    "Música clásica",
    "Química orgánica",
    "Botánica",
    "Geología",
]


def clean_para(s: str) -> str:
    s = s.replace("\t", " ").replace("\r", " ")
    s = re.sub(r"==+[^=]+==+", " ", s)
    s = re.sub(r"\[[^\]]{1,30}\]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fetch_wiki_docs(titles: list[str]) -> list[tuple[str, str]]:
    out = []
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": "20",
            "redirects": "1",
            "titles": "|".join(batch),
        }
        url = "https://es.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pages = data.get("query", {}).get("pages", {})
        for pid, page in pages.items():
            if int(pid) < 0:
                continue
            title = page.get("title", "").strip()
            ext = page.get("extract", "").strip()
            # Keep articles with >= 4 sentences and >= 600 chars
            paras = [clean_para(p) for p in ext.split("\n") if len(clean_para(p)) >= 50]
            joined = " || ".join(paras[:4])
            if len(joined) >= 600 and joined.count(".") >= 4:
                out.append((title, joined))
        time.sleep(1.0)
    out.sort(key=lambda x: x[0])
    return out[:20]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main():
    # Verify kb_es.tsv exists and check titles so summarize_20 is 100% disjoint from kb_es.tsv
    kb_path = OUT_DIR / "kb_es.tsv"
    assert kb_path.exists(), "Run build_kb_v11.py first!"
    kb_titles = set()
    with kb_path.open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 2:
                kb_titles.add(cols[1].lower())

    # 1. dev_calibration.tsv
    dev_path = OUT_DIR / "dev_calibration.tsv"
    with dev_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("qid\tlabel\tintent\texpected_title\tkey_concepts\tquery\n")
        for row in DEV_QUERIES:
            f.write("\t".join(row) + "\n")

    # 2. eval_encyclopedic_60.tsv
    enc_path = OUT_DIR / "eval_encyclopedic_60.tsv"
    missing_targets = []
    with enc_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("qid\texpected_intent\texpected_titles\tkey_concepts\tquery\n")
        for row in EVAL_ENCYCLOPEDIC_60:
            for t in row[2].split("|"):
                if t.lower() not in kb_titles:
                    missing_targets.append((row[0], t))
            f.write("\t".join(row) + "\n")
    if missing_targets:
        print(f"[WARN] Missing KB target titles for eval_encyclopedic_60: {missing_targets}")
    else:
        print("OK: All 60 encyclopedic eval targets verified present in kb_es.tsv!")

    # 3. eval_unanswerable_30.tsv
    un_path = OUT_DIR / "eval_unanswerable_30.tsv"
    with un_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("qid\tsubtype\tquery\n")
        for row in EVAL_UNANSWERABLE_30:
            f.write("\t".join(row) + "\n")

    # 4. eval_creative_10.tsv
    cre_path = OUT_DIR / "eval_creative_10.tsv"
    with cre_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("qid\tquery\n")
        for row in EVAL_CREATIVE_10:
            f.write("\t".join(row) + "\n")

    # 5. eval_summarize_20.tsv (held-out multi-paragraph docs NOT in kb_es.tsv)
    sum_docs = fetch_wiki_docs([t for t in SUMMARIZE_WIKI_TITLES if t.lower() not in kb_titles])
    assert len(sum_docs) == 20, f"Expected 20 held-out summarize docs, got {len(sum_docs)}"
    sum_path = OUT_DIR / "eval_summarize_20.tsv"
    with sum_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("qid\ttitle\tdocument_paragraphs\n")
        for idx, (title, paras) in enumerate(sum_docs, 1):
            f.write(f"sum_{idx:02d}\t{title}\t{paras}\n")
    print(f"OK: Fetched {len(sum_docs)} held-out multi-paragraph Spanish docs into {sum_path.name}")

    # 6. DATASETS_SHA256.json
    manifest_files = [
        "kb_es.tsv",
        "dev_calibration.tsv",
        "eval_encyclopedic_60.tsv",
        "eval_summarize_20.tsv",
        "eval_unanswerable_30.tsv",
        "eval_creative_10.tsv",
    ]
    manifest = {
        "version": "ALANA_0.11_CAMINO_A",
        "kb_documents": len(kb_titles),
        "dev_queries": len(DEV_QUERIES),
        "locked_eval_total": len(EVAL_ENCYCLOPEDIC_60) + len(sum_docs) + len(EVAL_UNANSWERABLE_30) + len(EVAL_CREATIVE_10),
        "files": {},
    }
    for fname in manifest_files:
        p = OUT_DIR / fname
        manifest["files"][fname] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    man_path = OUT_DIR / "DATASETS_SHA256.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"OK: Wrote {man_path} ({len(manifest_files)} datasets hashed)")


if __name__ == "__main__":
    main()
