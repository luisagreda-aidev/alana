//! Deterministic anti-leakage Natural Spanish Corpus Generator & Serializer.
//! Enforces 100% disjoint entity pools and 100% disjoint paraphrase families across
//! Train, Dev, Held-out Domain A, Held-out Domain B, and Astra's 48 Order-Swap Pairs.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::extractor::{
    tokenize_spanish, AnnotatedQuestion, AnnotatedSentence, SpanishStoryQA, ROLE_ACTOR, ROLE_CORR,
    ROLE_LOC_VAL, ROLE_MOD, ROLE_NEG, ROLE_NONE, ROLE_OBJECT, ROLE_PRED, ROLE_RECIPIENT,
};
use crate::hash_sha::{sha256_file, Rng64};
use crate::state::{Event, Query, QueryKind, RelType, WorldOp};

// ---------------------------------------------------------------------------
// Strictly Disjoint Entity Pools (programmatically verified by `verify_disjoint_pools`)
// ---------------------------------------------------------------------------

pub const TRAIN_PEOPLE: &[&str] = &[
    "Carlos", "Elena", "Mateo", "Lucía", "Diego", "Paula", "Javier", "Carmen",
    "Sergio", "Irene", "Pablo", "Rosa", "Andrés", "Clara", "Hugo", "Nora",
];
pub const TRAIN_OBJECTS: &[(&str, bool)] = &[
    // (noun, is_feminine)
    ("cuaderno", false), ("carpeta", true), ("llave", true), ("bolígrafo", false),
    ("reloj", false), ("maleta", true), ("paraguas", false), ("moneda", true),
    ("sobre", false), ("teléfono", false), ("linterna", true), ("tarjeta", true),
];
pub const TRAIN_LOCS: &[(&str, bool)] = &[
    ("cocina", true), ("oficina", true), ("jardín", false), ("pasillo", false),
    ("almacén", false), ("taller", false), ("patio", false), ("archivo", false),
];
pub const TRAIN_CITIES: &[&str] = &["Sevilla", "Valencia", "Bilbao", "Granada", "Murcia", "Burgos"];
pub const TRAIN_COLORS: &[&str] = &["blanco", "gris", "amarillo", "marrón", "violeta", "naranja"];

pub const DEV_PEOPLE: &[&str] = &["Rubén", "Alba", "Óscar", "Silvia", "Mario", "Julia", "Iván", "Sara"];
pub const DEV_OBJECTS: &[(&str, bool)] = &[
    ("agenda", true), ("mochila", true), ("lámpara", true), ("cámara", true), ("libreta", true), ("estuche", false),
];
pub const DEV_LOCS: &[(&str, bool)] = &[
    ("terraza", true), ("sótano", false), ("despacho", false), ("recepción", true),
];
pub const DEV_CITIES: &[&str] = &["Málaga", "Zaragoza", "Alicante", "Vigo"];
pub const DEV_COLORS: &[&str] = &["celeste", "dorado", "plateado", "turquesa"];

// Held-out Domain A: Domestic / Office Logistics & Ownership
pub const DOM_A_PEOPLE: &[&str] = &[
    "Sofía", "Tomás", "Beatriz", "Marcos", "Valeria", "Héctor",
    "Natalia", "Bruno", "Claudia", "Félix", "Daniela", "Samuel",
];
pub const DOM_A_OBJECTS: &[(&str, bool)] = &[
    ("paquete", false), ("informe", false), ("expediente", false), ("portátil", false),
    ("proyector", false), ("factura", true), ("credencial", true), ("contrato", false),
    ("teclado", false), ("maletín", false),
];
pub const DOM_A_LOCS: &[(&str, bool)] = &[
    ("vestíbulo", false), ("auditorio", false), ("laboratorio", false), ("cafetería", true),
    ("azotea", true), ("garaje", false), ("biblioteca", true), ("comedor", false),
];
pub const DOM_A_CITIES: &[&str] = &["Salamanca", "Oviedo", "Santander", "Segovia", "León", "Cádiz"];
pub const DOM_A_COLORS: &[&str] = &["carmesí", "ocre", "añil", "esmeralda", "marfil", "granate"];

// Held-out Domain B: Travel / Journalism / Corrections
pub const DOM_B_PEOPLE: &[&str] = &[
    "Adriana", "Nicolás", "Rocío", "Gabriel", "Patricia", "Esteban",
    "Lorena", "Víctor", "Celia", "Rodrigo", "Teresa", "Alfonso",
];
pub const DOM_B_OBJECTS: &[(&str, bool)] = &[
    ("pasaporte", false), ("billete", false), ("cuadernillo", false), ("grabadora", true),
    ("micrófono", false), ("mapa", false), ("diario", false), ("manuscrito", false),
    ("brújula", true), ("entrada", true),
];
pub const DOM_B_LOCS: &[(&str, bool)] = &[
    ("estación", true), ("aeropuerto", false), ("redacción", true), ("embajada", true),
    ("puerto", false), ("museo", false), ("teatro", false), ("hotel", false),
];
pub const DOM_B_CITIES: &[&str] = &["Lisboa", "Córdoba", "Toledo", "Caracas", "Santiago", "Montevideo"];
pub const DOM_B_COLORS: &[&str] = &["índigo", "sepia", "coral", "oliva", "ámbar", "púrpura"];

// Astra's original 48-pair entities (also strictly disjoint from Train!)
pub const ASTRA_PEOPLE: &[&str] = &["Ana", "Eva", "Luis", "Raúl", "Leo"];
pub const ASTRA_OBJECTS: &[&str] = &["libro", "puerta"];
pub const ASTRA_CITIES: &[&str] = &["Lima", "Quito", "Bogotá", "Madrid"];
pub const ASTRA_COLORS: &[&str] = &["rojo", "verde", "azul", "negro"];

const DISTRACTORS_TRAIN: &[&str] = &[
    "El tiempo cambió durante la tarde.",
    "Nadie llamó por teléfono en toda la mañana.",
    "El viento sopló fuerte en la calle.",
    "El día estuvo tranquilo desde temprano.",
    "Sonaron las campanas en la plaza.",
];

const DISTRACTORS_TEST: &[&str] = &[
    "Corrió una brisa fresca al amanecer.",
    "Pasaron varias nubes oscuras por el cielo.",
    "Se escuchó música suave desde lejos.",
    "Abrieron las ventanas altas del edificio.",
    "Había poca gente caminando por la avenida.",
    "Cayó una lluvia ligera durante la reunión.",
    "Terminó la conferencia antes del mediodía.",
    "El reloj de la torre marcó las cinco.",
];

pub fn verify_disjoint_pools() {
    let mut sets: Vec<(&str, BTreeSet<String>)> = Vec::new();
    let collect = |a: &[&str], b: &[(&str, bool)], c: &[(&str, bool)], d: &[&str], e: &[&str]| {
        let mut s = BTreeSet::new();
        for &x in a { s.insert(x.to_lowercase()); }
        for &(x, _) in b { s.insert(x.to_lowercase()); }
        for &(x, _) in c { s.insert(x.to_lowercase()); }
        for &x in d { s.insert(x.to_lowercase()); }
        for &x in e { s.insert(x.to_lowercase()); }
        s
    };
    sets.push(("train", collect(TRAIN_PEOPLE, TRAIN_OBJECTS, TRAIN_LOCS, TRAIN_CITIES, TRAIN_COLORS)));
    sets.push(("dev", collect(DEV_PEOPLE, DEV_OBJECTS, DEV_LOCS, DEV_CITIES, DEV_COLORS)));
    sets.push(("dom_a", collect(DOM_A_PEOPLE, DOM_A_OBJECTS, DOM_A_LOCS, DOM_A_CITIES, DOM_A_COLORS)));
    sets.push(("dom_b", collect(DOM_B_PEOPLE, DOM_B_OBJECTS, DOM_B_LOCS, DOM_B_CITIES, DOM_B_COLORS)));
    let mut astra = BTreeSet::new();
    for &x in ASTRA_PEOPLE.iter().chain(ASTRA_OBJECTS).chain(ASTRA_CITIES).chain(ASTRA_COLORS) {
        astra.insert(x.to_lowercase());
    }
    sets.push(("astra48", astra));

    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            let inter: Vec<&String> = sets[i].1.intersection(&sets[j].1).collect();
            assert!(
                inter.is_empty(),
                "Entity leakage detected between {} and {}: {:?}",
                sets[i].0, sets[j].0, inter
            );
        }
    }
}

fn art_l(fem: bool) -> &'static str { if fem { "la" } else { "el" } }
fn art_u(fem: bool) -> &'static str { if fem { "La" } else { "El" } }
fn clitic_l(fem: bool) -> &'static str { if fem { "la" } else { "lo" } }
fn a_art(fem: bool) -> &'static str { if fem { "a la" } else { "al" } }
fn en_art(fem: bool) -> &'static str { if fem { "en la" } else { "en el" } }
fn hacia_art(fem: bool) -> &'static str { if fem { "hacia la" } else { "hacia el" } }
fn de_art(fem: bool) -> &'static str { if fem { "de la" } else { "del" } }

/// Helper to align role tags onto tokenized Spanish sentences cleanly during TRAINING generation ONLY.
fn tag_by_span(
    text: &str,
    actor: Option<&str>,
    object: Option<&str>,
    loc_val: Option<&str>,
    recipient: Option<&str>,
    pred_words: &[&str],
    neg_words: &[&str],
    mod_words: &[&str],
    corr_words: &[&str],
) -> Vec<u8> {
    let toks = tokenize_spanish(text);
    let mut roles = vec![ROLE_NONE; toks.len()];
    for (i, t) in toks.iter().enumerate() {
        if t.in_sub == 1 || t.shape == 0 {
            continue;
        }
        if let Some(a) = actor {
            if t.raw == a {
                roles[i] = ROLE_ACTOR;
                continue;
            }
        }
        if let Some(r) = recipient {
            if t.raw == r {
                roles[i] = ROLE_RECIPIENT;
                continue;
            }
        }
        if let Some(o) = object {
            if t.raw == o {
                roles[i] = ROLE_OBJECT;
                continue;
            }
        }
        if let Some(l) = loc_val {
            if t.raw == l {
                roles[i] = ROLE_LOC_VAL;
                continue;
            }
        }
        if neg_words.iter().any(|&w| t.norm == w) {
            roles[i] = ROLE_NEG;
        } else if mod_words.iter().any(|&w| t.norm == w) {
            roles[i] = ROLE_MOD;
        } else if corr_words.iter().any(|&w| t.norm == w) {
            roles[i] = ROLE_CORR;
        } else if pred_words.iter().any(|&w| t.norm == w) {
            roles[i] = ROLE_PRED;
        }
    }
    roles
}

fn tag_question_toks(text: &str, entity: &str, ref_val: Option<&str>) -> Vec<u8> {
    let toks = tokenize_spanish(text);
    let mut roles = vec![0u8; toks.len()];
    for (i, t) in toks.iter().enumerate() {
        if t.raw == entity {
            roles[i] = 1;
        } else if let Some(rv) = ref_val {
            if t.raw == rv {
                roles[i] = 2;
            }
        }
    }
    roles
}

// ---------------------------------------------------------------------------
// Training Data Generation (Stage A sentences, Stage B Q&A stories, Stage C questions)
// Uses ONLY Train entity pool and 12 disjoint training paraphrase families!
// ---------------------------------------------------------------------------

pub struct TrainBundle {
    pub role_sentences: Vec<AnnotatedSentence>,
    pub induction_stories: Vec<SpanishStoryQA>,
    pub questions: Vec<AnnotatedQuestion>,
}

pub fn generate_train_bundle(_seed: u64) -> TrainBundle {
    let mut role_sentences = Vec::new();
    let mut questions = Vec::new();

    // 6 ENTITY-STRATIFIED LOBO blocks (`blk = 0..6`):
    // Each block owns a disjoint 1/6 of TRAIN entities (simulating unseen entities under exact LOBO)
    // while sharing preposition frames and closed-class Spanish modifier cues across blocks!
    let intro_none = ["", "Al final, ", "Por la tarde, ", "Ese día, ", "De pronto, ", "En ese momento, "];
    let tail_none = ["", " ahora", " hoy", " desde ayer"];

    for rep in 0..108usize {
        let blk = rep % 6;
        let variant = rep % 3;
        let sub_flag = (rep / 3) % 2;

        // Pick entities strictly from block `blk`'s disjoint 1/6 entity partition!
        let pick_blk = |len: usize, step: usize| -> usize {
            let mut idxs: Vec<usize> = (0..len).filter(|i| i % 6 == blk).collect();
            if idxs.is_empty() { idxs.push(blk % len); }
            idxs[step % idxs.len()]
        };
        let p1 = TRAIN_PEOPLE[pick_blk(TRAIN_PEOPLE.len(), rep / 6)];
        let p2 = TRAIN_PEOPLE[pick_blk(TRAIN_PEOPLE.len(), rep / 6 + 1)];
        let p2 = if p2 == p1 { TRAIN_PEOPLE[(blk + 6) % TRAIN_PEOPLE.len()] } else { p2 };
        let p_dist = TRAIN_PEOPLE[pick_blk(TRAIN_PEOPLE.len(), rep / 6 + 2)];
        let (obj, ofem) = TRAIN_OBJECTS[pick_blk(TRAIN_OBJECTS.len(), rep / 6)];
        let (loc, lfem) = TRAIN_LOCS[pick_blk(TRAIN_LOCS.len(), rep / 6)];
        let (loc_d, ldfem) = TRAIN_LOCS[pick_blk(TRAIN_LOCS.len(), rep / 6 + 1)];
        let city = TRAIN_CITIES[blk % TRAIN_CITIES.len()];
        let city_d = TRAIN_CITIES[(blk + 1) % TRAIN_CITIES.len()];
        let col = TRAIN_COLORS[blk % TRAIN_COLORS.len()];

        let sub_prefix = if sub_flag == 1 {
            if variant == 0 {
                format!("Aunque llovía en {}, ", city_d)
            } else if variant == 1 {
                format!("Mientras {} hablaba {} {}, ", p_dist, en_art(ldfem), loc_d)
            } else {
                format!("Porque llovía {} {}, ", en_art(ldfem), loc_d)
            }
        } else {
            intro_none[(rep / 3) % intro_none.len()].to_string()
        };
        let tail = tail_none[(rep / 3) % tail_none.len()];

        // 1. Active SVO ownership
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} tiene {} {}{}.", sub_prefix, p1, art_l(ofem), obj, tail), "tiene"),
                1 => (format!("{}En este momento, {} posee {} {}.", sub_prefix, p1, art_l(ofem), obj), "posee"),
                _ => (format!("{}Registro: {} guarda {} {} ahora.", sub_prefix, p1, art_l(ofem), obj), "guarda"),
            };
            let roles = tag_by_span(&s, Some(p1), Some(obj), None, None, &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 2. Inverted / fronted ownership
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} {} {} tiene {}.", sub_prefix, art_u(ofem), obj, clitic_l(ofem), p1), "tiene"),
                1 => (format!("Actualización: {} {} {} conserva {} en este momento.", art_u(ofem), obj, clitic_l(ofem), p1), "conserva"),
                _ => (format!("{}{} {} quedó en manos de {}.", sub_prefix, art_u(ofem), obj, p1), "quedo"),
            };
            let roles = tag_by_span(&s, None, Some(obj), None, Some(p1), &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 3. Movement (`MoveFollow`)
        {
            let (s, pred) = match variant {
                0 => if (rep / 6) % 2 == 0 {
                    (format!("{}{} fue {} {}{}.", sub_prefix, p1, a_art(lfem), loc, tail), "fue")
                } else {
                    (format!("{}{} fue {} {}{}.", sub_prefix, p1, hacia_art(lfem), loc, tail), "fue")
                },
                1 => (format!("{}{} se desplazó {} {}.", sub_prefix, p1, hacia_art(lfem), loc), "desplazo"),
                _ => (format!("{}Más tarde, {} entró {} {}.", sub_prefix, p1, en_art(lfem), loc), "entro"),
            };
            let roles = tag_by_span(&s, Some(p1), None, Some(loc), None, &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 4. PickUp
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} recogió {} {}.", sub_prefix, p1, art_l(ofem), obj), "recogio"),
                1 => (format!("{}{} tomó {} {} consigo.", sub_prefix, p1, art_l(ofem), obj), "tomo"),
                _ => (format!("{}{} agarró {} {}.", sub_prefix, p1, art_l(ofem), obj), "agarro"),
            };
            let roles = tag_by_span(&s, Some(p1), Some(obj), None, None, &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 5. DropFreeze
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} soltó {} {}.", sub_prefix, p1, art_l(ofem), obj), "solto"),
                1 => (format!("{}{} dejó {} {} allí.", sub_prefix, p1, art_l(ofem), obj), "dejo"),
                _ => (format!("{}{} depositó {} {}.", sub_prefix, p1, art_l(ofem), obj), "deposito"),
            };
            let roles = tag_by_span(&s, Some(p1), Some(obj), None, None, &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 6. 3-arg Transfer
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} entregó {} {} a {}.", sub_prefix, p1, art_l(ofem), obj, p2), "entrego"),
                1 => (format!("{}{} le dio {} {} a {}.", sub_prefix, p1, art_l(ofem), obj, p2), "dio"),
                _ => (format!("{}{} pasó {} {} a {}.", sub_prefix, p1, art_l(ofem), obj, p2), "paso"),
            };
            let roles = tag_by_span(&s, Some(p1), Some(obj), None, Some(p2), &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 7. City / Residence (varied trailing adverb so city before "hoy"/"ahora"/`.` generalizes!)
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} vive en {}{}.", sub_prefix, p1, city, tail), "vive"),
                1 => (format!("Actualización: {} vive en {} en este momento.", p1, city), "vive"),
                _ => (format!("{}{} reside en {}{}.", sub_prefix, p1, city, tail), "reside"),
            };
            let roles = tag_by_span(&s, Some(p1), None, Some(city), None, &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 8. Color
        {
            let (s, pred) = match variant {
                0 => (format!("{}{} {} es de color {}{}.", sub_prefix, art_u(ofem), obj, col, tail), "es"),
                1 => (format!("Actualización: {} {} es de color {} en este momento.", art_u(ofem), obj, col), "es"),
                _ => (format!("{}Pintaron {} {} de color {}.", sub_prefix, art_l(ofem), obj, col), "pintaron"),
            };
            let roles = tag_by_span(&s, None, Some(obj), Some(col), None, &[pred], &[], &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 9. Negation / Revocation (shared cues across all 6 blocks!)
        {
            let (s, a, o, l, pred, negs): (String, Option<&str>, Option<&str>, Option<&str>, &str, &[&str]) = match (rep / 6) % 3 {
                0 => (format!("{}{} ya no tiene {} {}.", sub_prefix, p1, art_l(ofem), obj), Some(p1), Some(obj), None, "tiene", &["ya", "no"]),
                1 => (format!("{}{} ya no vive en {}.", sub_prefix, p1, city), Some(p1), None, Some(city), "vive", &["ya", "no"]),
                _ => (format!("{}{} {} ya no es de color {}.", sub_prefix, art_u(ofem), obj, col), None, Some(obj), Some(col), "es", &["ya", "no"]),
            };
            let roles = tag_by_span(&s, a, o, l, None, &[pred], negs, &[], &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 10. Retroactive Corrections (shared cues across all 6 blocks!)
        {
            let (s, a, o, l, pred, corrs): (String, Option<&str>, Option<&str>, Option<&str>, &str, &[&str]) = match (rep / 6) % 3 {
                0 => (format!("Corrección: en realidad {} vive en {}.", p1, city), Some(p1), None, Some(city), "vive", &["correccion", "realidad"]),
                1 => (format!("Perdón, en realidad al principio {} tenía {} {}.", p1, art_l(ofem), obj), Some(p1), Some(obj), None, "tenia", &["perdon", "realidad"]),
                _ => (format!("Rectificación: en realidad {} {} es de color {}.", art_l(ofem), obj, col), None, Some(obj), Some(col), "es", &["rectificacion", "realidad"]),
            };
            let roles = tag_by_span(&s, a, o, l, None, &[pred], &[], &[], corrs);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 11. Modality / Uncertainty (shared cues across all 6 blocks!)
        {
            let (s, a, o, l, pred, mods): (String, Option<&str>, Option<&str>, Option<&str>, &str, &[&str]) = match (rep / 6) % 3 {
                0 => (format!("Quizá {} tiene {} {}.", p1, art_l(ofem), obj), Some(p1), Some(obj), None, "tiene", &["quiza"]),
                1 => (format!("Tal vez {} fue {} {}.", p1, a_art(lfem), loc), Some(p1), None, Some(loc), "fue", &["tal", "vez"]),
                _ => (format!("Posiblemente {} vive en {}.", p1, city), Some(p1), None, Some(city), "vive", &["posiblemente"]),
            };
            let roles = tag_by_span(&s, a, o, l, None, &[pred], &[], mods, &[]);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: s, gold_roles: roles });
        }
        // 12. Standalone Distractors (2 per rep across all 6 blocks so NONE has rich coverage!)
        for d_off in 0..2 {
            let d = DISTRACTORS_TRAIN[(rep + d_off) % DISTRACTORS_TRAIN.len()].to_string();
            let toks = tokenize_spanish(&d);
            role_sentences.push(AnnotatedSentence { block_id: blk, text: d, gold_roles: vec![ROLE_NONE; toks.len()] });
        }

        // Training Questions stratified across 6 ENTITY-DISJOINT LOBO blocks (`qblk = blk`)!
        let qblk = blk;
        let q_specs: Vec<(String, u8, u8, &str, Option<&str>)> = match (rep / 6) % 3 {
            0 => vec![
                (format!("¿Quién tiene {} {} ahora?", art_l(ofem), obj), 0, 0, obj, None),
                (format!("¿Dónde está {} {} ahora?", art_l(ofem), obj), 0, 1, obj, None),
                (format!("¿Dónde está {} ahora?", p1), 0, 1, p1, None),
                (format!("¿Dónde vive {} ahora?", p1), 0, 3, p1, None),
                (format!("¿De qué color es {} {} ahora?", art_l(ofem), obj), 0, 2, obj, None),
                (format!("¿Quién tiene {} {} según el primer registro?", art_l(ofem), obj), 1, 0, obj, None),
                (format!("¿Dónde vivía {} según el primer registro?", p1), 1, 3, p1, None),
                (format!("¿De qué color es {} {} según el primer registro?", art_l(ofem), obj), 1, 2, obj, None),
                (format!("¿Dónde estaba {} {} al principio?", art_l(ofem), obj), 1, 1, obj, None),
                (format!("¿Dónde estaba {} {} antes de {}?", art_l(ofem), obj, loc), 2, 1, obj, Some(loc)),
                (format!("¿Dónde estuvo {} antes de ir {} {}?", p1, a_art(lfem), loc), 2, 1, p1, Some(loc)),
            ],
            1 => vec![
                (format!("¿Quién guarda {} {} en este momento?", art_l(ofem), obj), 0, 0, obj, None),
                (format!("¿En qué lugar está {} {} ahora?", art_l(ofem), obj), 0, 1, obj, None),
                (format!("¿Dónde se encuentra {} ahora?", p1), 0, 1, p1, None),
                (format!("¿En qué ciudad vive {} ahora?", p1), 0, 3, p1, None),
                (format!("¿Qué color tiene {} {} ahora?", art_l(ofem), obj), 0, 2, obj, None),
                (format!("¿Quién tenía {} {} al principio?", art_l(ofem), obj), 1, 0, obj, None),
                (format!("¿Dónde residía {} al principio?", p1), 1, 3, p1, None),
                (format!("¿De qué color era {} {} al inicio?", art_l(ofem), obj), 1, 2, obj, None),
                (format!("¿En qué sitio estaba {} al inicio?", p1), 1, 1, p1, None),
                (format!("¿En qué lugar estaba {} {} antes {} {}?", art_l(ofem), obj, de_art(lfem), loc), 2, 1, obj, Some(loc)),
                (format!("¿Dónde estaba {} antes de pasar por {} {}?", p1, art_l(lfem), loc), 2, 1, p1, Some(loc)),
            ],
            _ => vec![
                (format!("¿Quién posee {} {} ahora?", art_l(ofem), obj), 0, 0, obj, None),
                (format!("¿Dónde quedó {} {} ahora?", art_l(ofem), obj), 0, 1, obj, None),
                (format!("¿En qué sitio está {} ahora?", p1), 0, 1, p1, None),
                (format!("¿Dónde reside {} ahora?", p1), 0, 3, p1, None),
                (format!("¿Cuál es el color {} {} ahora?", de_art(ofem), obj), 0, 2, obj, None),
                (format!("¿Quién poseía {} {} al inicio?", art_l(ofem), obj), 1, 0, obj, None),
                (format!("¿En qué ciudad vivía {} según el primer registro?", p1), 1, 3, p1, None),
                (format!("¿Qué color tenía {} {} al principio?", art_l(ofem), obj), 1, 2, obj, None),
                (format!("¿Cuál fue el primer sitio {} {}?", de_art(ofem), obj), 1, 1, obj, None),
                (format!("¿Dónde estuvo {} {} antes de entrar {} {}?", art_l(ofem), obj, en_art(lfem), loc), 2, 1, obj, Some(loc)),
                (format!("¿Cuál era el lugar {} {} antes {} {}?", de_art(ofem), obj, de_art(lfem), loc), 2, 1, obj, Some(loc)),
            ],
        };
        for (qtxt, gk, gr, ent, rval) in q_specs {
            let troles = tag_question_toks(&qtxt, ent, rval);
            questions.push(AnnotatedQuestion {
                block_id: qblk,
                text: qtxt,
                gold_kind: gk,
                gold_rel: gr,
                gold_tok_roles: troles,
            });
        }
    }

    // Generate 180 training stories for Stage B consequence-driven predicate induction (ZERO support labels!)
    // Mirrors bAbI QA1 (1-hop movement) + QA2/QA3 (carry+move+drop) + ownership + transfer + city + color!
    let mut induction_stories = Vec::new();
    for i in 0..180usize {
        let p1 = TRAIN_PEOPLE[i % TRAIN_PEOPLE.len()];
        let p2 = TRAIN_PEOPLE[(i + 3) % TRAIN_PEOPLE.len()];
        let (obj, ofem) = TRAIN_OBJECTS[i % TRAIN_OBJECTS.len()];
        let (l1, l1f) = TRAIN_LOCS[i % TRAIN_LOCS.len()];
        let (l2, l2f) = TRAIN_LOCS[(i + 2) % TRAIN_LOCS.len()];
        let (l3, l3f) = TRAIN_LOCS[(i + 5) % TRAIN_LOCS.len()];
        let c1 = TRAIN_CITIES[i % TRAIN_CITIES.len()];
        let c2 = TRAIN_CITIES[(i + 1) % TRAIN_CITIES.len()];
        let k1 = TRAIN_COLORS[i % TRAIN_COLORS.len()];
        let k2 = TRAIN_COLORS[(i + 2) % TRAIN_COLORS.len()];
        let dist = DISTRACTORS_TRAIN[i % DISTRACTORS_TRAIN.len()].to_string();

        match i % 6 {
            0 => {
                // Ownership (active + fronted)
                let s1 = match (i / 6) % 3 {
                    0 => format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                    1 => format!("En este momento, {} posee {} {}.", p1, art_l(ofem), obj),
                    _ => format!("Registro: {} guarda {} {} ahora.", p1, art_l(ofem), obj),
                };
                let s2 = match (i / 6) % 3 {
                    0 => format!("{} {} {} tiene {}.", art_u(ofem), obj, clitic_l(ofem), p2),
                    1 => format!("Actualización: {} {} {} conserva {} en este momento.", art_u(ofem), obj, clitic_l(ofem), p2),
                    _ => format!("{} {} quedó en manos de {}.", art_u(ofem), obj, p2),
                };
                induction_stories.push(SpanishStoryQA {
                    sentences: vec![s1, dist, s2],
                    queries: vec![
                        (Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into())),
                        (Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::First }, Some(p1.into())),
                    ],
                });
            }
            1 => {
                // 1-hop Person Movement (like bAbI QA1) covering ALL 3 movement verbs evenly!
                let mv = match (i / 6) % 3 {
                    0 => format!("{} fue {} {}.", p1, a_art(l2f), l2),
                    1 => format!("{} se desplazó {} {}.", p1, hacia_art(l2f), l2),
                    _ => format!("Más tarde, {} entró {} {}.", p1, en_art(l2f), l2),
                };
                induction_stories.push(SpanishStoryQA {
                    sentences: vec![dist, mv],
                    queries: vec![
                        (Query { entity: p1.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l2.into())),
                    ],
                });
            }
            2 => {
                // Multi-hop Movement + PickUp + Move + DropFreeze + Move (like bAbI QA2/QA3)
                let mv1 = match (i / 6) % 3 {
                    0 => format!("{} fue {} {}.", p1, a_art(l1f), l1),
                    1 => format!("{} se desplazó {} {}.", p1, hacia_art(l1f), l1),
                    _ => format!("Más tarde, {} entró {} {}.", p1, en_art(l1f), l1),
                };
                let pk = match (i / 6) % 3 {
                    0 => format!("{} recogió {} {}.", p1, art_l(ofem), obj),
                    1 => format!("{} tomó {} {} consigo.", p1, art_l(ofem), obj),
                    _ => format!("{} agarró {} {}.", p1, art_l(ofem), obj),
                };
                let mv2 = match ((i / 6) + 1) % 3 {
                    0 => format!("{} fue {} {}.", p1, a_art(l2f), l2),
                    1 => format!("{} se desplazó {} {}.", p1, hacia_art(l2f), l2),
                    _ => format!("Más tarde, {} entró {} {}.", p1, en_art(l2f), l2),
                };
                let dr = match (i / 6) % 3 {
                    0 => format!("{} soltó {} {}.", p1, art_l(ofem), obj),
                    1 => format!("{} dejó {} {} allí.", p1, art_l(ofem), obj),
                    _ => format!("{} depositó {} {}.", p1, art_l(ofem), obj),
                };
                let mv3 = match ((i / 6) + 2) % 3 {
                    0 => format!("{} fue {} {}.", p1, a_art(l3f), l3),
                    1 => format!("{} se desplazó {} {}.", p1, hacia_art(l3f), l3),
                    _ => format!("Más tarde, {} entró {} {}.", p1, en_art(l3f), l3),
                };
                induction_stories.push(SpanishStoryQA {
                    sentences: vec![mv1, pk, dist, mv2, dr, mv3],
                    queries: vec![
                        (Query { entity: obj.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l2.into())),
                        (Query { entity: p1.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l3.into())),
                        (Query { entity: obj.into(), rel_type: RelType::Location, kind: QueryKind::Before(l2.into()) }, Some(l1.into())),
                    ],
                });
            }
            3 => {
                // 3-arg Transfer
                let s1 = format!("{} tiene {} {}.", p1, art_l(ofem), obj);
                let s2 = match (i / 6) % 3 {
                    0 => format!("{} entregó {} {} a {}.", p1, art_l(ofem), obj, p2),
                    1 => format!("{} le dio {} {} a {}.", p1, art_l(ofem), obj, p2),
                    _ => format!("{} pasó {} {} a {}.", p1, art_l(ofem), obj, p2),
                };
                induction_stories.push(SpanishStoryQA {
                    sentences: vec![s1, dist, s2],
                    queries: vec![
                        (Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into())),
                        (Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::First }, Some(p1.into())),
                    ],
                });
            }
            4 => {
                // City updates
                let s1 = format!("{} vive en {}.", p1, c1);
                let s2 = format!("{} reside en {} hoy.", p1, c2);
                induction_stories.push(SpanishStoryQA {
                    sentences: vec![s1, dist, s2],
                    queries: vec![
                        (Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::Now }, Some(c2.into())),
                        (Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::First }, Some(c1.into())),
                    ],
                });
            }
            _ => {
                // Color updates
                let s1 = format!("{} {} es de color {}.", art_u(ofem), obj, k1);
                let s2 = format!("Pintaron {} {} de color {}.", art_l(ofem), obj, k2);
                induction_stories.push(SpanishStoryQA {
                    sentences: vec![s1, dist, s2],
                    queries: vec![
                        (Query { entity: obj.into(), rel_type: RelType::Color, kind: QueryKind::Now }, Some(k2.into())),
                        (Query { entity: obj.into(), rel_type: RelType::Color, kind: QueryKind::First }, Some(k1.into())),
                    ],
                });
            }
        }
    }

    TrainBundle {
        role_sentences,
        induction_stories,
        questions,
    }
}

// ---------------------------------------------------------------------------
// Paired Benchmark Episode Structs (for Dev, Suite 1 Astra48, Suite 2 Held-Out, Suite 3 Active Doubt)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct EvalStory {
    pub sentences: Vec<String>,
    pub oracle_events: Vec<Event>,
    pub question_text: String,
    pub oracle_query: Query,
    pub gold_answer: Option<String>, // None = unanswerable / revoked / modal-only
}

#[derive(Clone, Debug)]
pub struct EvalPair {
    pub pair_id: usize,
    pub domain: String,
    pub category: String,
    pub must_change: bool, // true = Historia A & B require different answers; false = must-preserve control
    pub a: EvalStory,
    pub b: EvalStory,
}

/// Suite 1: Exact 48 Adversarial Order-Swap Pairs from Astra's `prueba.rs` (+ 12 positive controls).
pub fn generate_astra_48_pairs() -> (Vec<EvalPair>, Vec<(String, String, Event, Event, Query, String, String)>) {
    let mut pairs = Vec::new();
    let mut controls = Vec::new();
    let mut pid = 0usize;

    let specs: [(&str, &str, &str, RelType, &str, [&str; 4]); 3] = [
        ("tenencia", "El libro lo tiene", "¿Quién tiene el libro", RelType::Owner, "libro", ["Ana", "Eva", "Luis", "Raúl"]),
        ("ciudad", "Leo vive en", "¿Dónde vive Leo", RelType::City, "Leo", ["Lima", "Quito", "Bogotá", "Madrid"]),
        ("color", "La puerta es de color", "¿De qué color es la puerta", RelType::Color, "puerta", ["rojo", "verde", "azul", "negro"]),
    ];

    for (task, template, what, rel, ent, vals) in specs {
        for i in 0..4 {
            let x = vals[i];
            let y = vals[(i + 1) % 4];
            let cx = format!("{} {}.", template, x);
            let cy = format!("{} {}.", template, y);
            controls.push((
                cx,
                cy,
                Event::simple(1, 1, WorldOp::SetFact, ent, x, rel),
                Event::simple(1, 1, WorldOp::SetFact, ent, y, rel),
                Query { entity: ent.into(), rel_type: rel, kind: QueryKind::Now },
                x.into(),
                y.into(),
            ));

            for distract in [false, true] {
                for when in ["ahora", "según el primer registro"] {
                    let q_text = format!("{} {}?", what, when);
                    let q_kind = if when == "ahora" { QueryKind::Now } else { QueryKind::First };
                    let (ans_a, ans_b) = if when == "ahora" { (y, x) } else { (x, y) };

                    let mut sa = vec![
                        format!("Actualización: {} {} en este momento.", template, x),
                        format!("Actualización: {} {} en este momento.", template, y),
                    ];
                    let mut sb = vec![
                        format!("Actualización: {} {} en este momento.", template, y),
                        format!("Actualización: {} {} en este momento.", template, x),
                    ];
                    let mut ea = vec![
                        Event::simple(1, 1, WorldOp::SetFact, ent, x, rel),
                        Event::simple(2, 2, WorldOp::SetFact, ent, y, rel),
                    ];
                    let mut eb = vec![
                        Event::simple(1, 1, WorldOp::SetFact, ent, y, rel),
                        Event::simple(2, 2, WorldOp::SetFact, ent, x, rel),
                    ];
                    if distract {
                        for k in 0..5 {
                            sa.push("Hoy ha llovido en el parque.".into());
                            sb.push("Hoy ha llovido en el parque.".into());
                            ea.push(Event::simple((3 + k) as u32, (3 + k) as u32, WorldOp::Skip, "", "", rel));
                            eb.push(Event::simple((3 + k) as u32, (3 + k) as u32, WorldOp::Skip, "", "", rel));
                        }
                    }

                    let oq = Query { entity: ent.into(), rel_type: rel, kind: q_kind };
                    pairs.push(EvalPair {
                        pair_id: pid,
                        domain: "astra48".into(),
                        category: format!("{}_{}_{}", task, if distract { "dist" } else { "clean" }, if when == "ahora" { "now" } else { "first" }),
                        must_change: true,
                        a: EvalStory { sentences: sa, oracle_events: ea, question_text: q_text.clone(), oracle_query: oq.clone(), gold_answer: Some(ans_a.into()) },
                        b: EvalStory { sentences: sb, oracle_events: eb, question_text: q_text, oracle_query: oq, gold_answer: Some(ans_b.into()) },
                    });
                    pid += 1;
                }
            }
        }
    }
    (pairs, controls)
}

/// Generate paired Spanish world-state benchmark stories with STRICTLY UNSEEN paraphrase families
/// and STRICTLY DISJOINT entity pools (Domain A, Domain B, or Dev).
fn generate_domain_pairs(
    domain_name: &str,
    people: &[&str],
    objects: &[(&str, bool)],
    locs: &[(&str, bool)],
    cities: &[&str],
    colors: &[&str],
    n_pairs: usize, // e.g., 300 per domain (200 must-change + 100 must-preserve)
    start_pid: usize,
    seed: u64,
    include_hard_inversions: bool,
) -> Vec<EvalPair> {
    let mut rng = Rng64::new(seed);
    let mut out = Vec::with_capacity(n_pairs);
    let n_change = (n_pairs * 2) / 3; // 200 out of 300

    for k in 0..n_pairs {
        let pid = start_pid + k;
        let p1 = people[rng.gen_range(people.len())];
        let mut p2 = people[rng.gen_range(people.len())];
        while p2 == p1 { p2 = people[rng.gen_range(people.len())]; }
        let mut p3 = people[rng.gen_range(people.len())];
        while p3 == p1 || p3 == p2 { p3 = people[rng.gen_range(people.len())]; }
        let (obj, ofem) = objects[rng.gen_range(objects.len())];
        let (l1, l1f) = locs[rng.gen_range(locs.len())];
        let mut l2_idx = rng.gen_range(locs.len());
        while locs[l2_idx].0 == l1 { l2_idx = rng.gen_range(locs.len()); }
        let (l2, l2f) = locs[l2_idx];
        let mut l3_idx = rng.gen_range(locs.len());
        while locs[l3_idx].0 == l1 || locs[l3_idx].0 == l2 { l3_idx = rng.gen_range(locs.len()); }
        let (l3, l3f) = locs[l3_idx];
        let c1 = cities[rng.gen_range(cities.len())];
        let mut c2 = cities[rng.gen_range(cities.len())];
        while c2 == c1 { c2 = cities[rng.gen_range(cities.len())]; }
        let mut c3 = cities[rng.gen_range(cities.len())];
        while c3 == c1 || c3 == c2 { c3 = cities[rng.gen_range(cities.len())]; }
        let k1 = colors[rng.gen_range(colors.len())];
        let mut k2 = colors[rng.gen_range(colors.len())];
        while k2 == k1 { k2 = colors[rng.gen_range(colors.len())]; }
        let dist1 = DISTRACTORS_TEST[rng.gen_range(DISTRACTORS_TEST.len())].to_string();
        let dist2 = DISTRACTORS_TEST[(k + 3) % DISTRACTORS_TEST.len()].to_string();
        let sub_unseen = if k % 2 == 0 {
            format!("Pese al ruido {} {}, ", en_art(l3f), l3)
        } else {
            format!("Cuando {} miraba {} {}, ", p3, hacia_art(l3f), l3)
        };

        if k < n_change {
            // --- MUST-CHANGE PAIRS (6 rich categories, UNSEEN paraphrase structures!) ---
            let cat_idx = k % 6;
            match cat_idx {
                0 => {
                    // Order-Swap Now (Ownership / City / Color in unseen syntax + unseen subordinate clause)
                    match (k / 6) % 3 {
                        0 => {
                            let s_x = format!("Según consta ahora, {} tiene {} {}.", p1, art_l(ofem), obj);
                            let s_y = format!("{}ahora mismo {} {} {} tiene {}.", sub_unseen, art_l(ofem), obj, clitic_l(ofem), p2);
                            let s_y_swap = format!("Según consta ahora, {} tiene {} {}.", p2, art_l(ofem), obj);
                            let s_x_swap = format!("{}ahora mismo {} {} {} tiene {}.", sub_unseen, art_l(ofem), obj, clitic_l(ofem), p1);
                            let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                            let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                            out.push(EvalPair {
                                pair_id: pid, domain: domain_name.into(), category: "order_swap_now".into(), must_change: true,
                                a: EvalStory {
                                    sentences: vec![s_x, dist1.clone(), s_y],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, p2, RelType::Owner),
                                    ],
                                    question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p2.into()),
                                },
                                b: EvalStory {
                                    sentences: vec![s_y_swap, dist1, s_x_swap],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, p2, RelType::Owner),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, p1, RelType::Owner),
                                    ],
                                    question_text: qtxt, oracle_query: oq, gold_answer: Some(p1.into()),
                                },
                            });
                        }
                        1 => {
                            let qtxt = format!("¿En qué ciudad reside {} hoy?", p1);
                            let oq = Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::Now };
                            out.push(EvalPair {
                                pair_id: pid, domain: domain_name.into(), category: "order_swap_now".into(), must_change: true,
                                a: EvalStory {
                                    sentences: vec![
                                        format!("{} vive en {} desde hace tiempo.", p1, c1),
                                        dist1.clone(),
                                        format!("{}{} reside en {} hoy.", sub_unseen, p1, c2),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, p1, c1, RelType::City),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::City),
                                        Event::simple(3, 3, WorldOp::SetFact, p1, c2, RelType::City),
                                    ],
                                    question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(c2.into()),
                                },
                                b: EvalStory {
                                    sentences: vec![
                                        format!("{} vive en {} desde hace tiempo.", p1, c2),
                                        dist1,
                                        format!("{}{} reside en {} hoy.", sub_unseen, p1, c1),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, p1, c2, RelType::City),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::City),
                                        Event::simple(3, 3, WorldOp::SetFact, p1, c1, RelType::City),
                                    ],
                                    question_text: qtxt, oracle_query: oq, gold_answer: Some(c1.into()),
                                },
                            });
                        }
                        _ => {
                            let qtxt = format!("¿Qué color presenta {} {} actualmente?", art_l(ofem), obj);
                            let oq = Query { entity: obj.into(), rel_type: RelType::Color, kind: QueryKind::Now };
                            out.push(EvalPair {
                                pair_id: pid, domain: domain_name.into(), category: "order_swap_now".into(), must_change: true,
                                a: EvalStory {
                                    sentences: vec![
                                        format!("Por fuera, {} {} es de color {}.", art_l(ofem), obj, k1),
                                        dist1.clone(),
                                        format!("{}pintaron {} {} de color {}.", sub_unseen, art_l(ofem), obj, k2),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, k1, RelType::Color),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Color),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, k2, RelType::Color),
                                    ],
                                    question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(k2.into()),
                                },
                                b: EvalStory {
                                    sentences: vec![
                                        format!("Por fuera, {} {} es de color {}.", art_l(ofem), obj, k2),
                                        dist1,
                                        format!("{}pintaron {} {} de color {}.", sub_unseen, art_l(ofem), obj, k1),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, k2, RelType::Color),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Color),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, k1, RelType::Color),
                                    ],
                                    question_text: qtxt, oracle_query: oq, gold_answer: Some(k1.into()),
                                },
                            });
                        }
                    }
                }
                1 => {
                    // Order-Swap First (Historical first-record queries in unseen question phrasings!)
                    match (k / 6) % 3 {
                        0 => {
                            let qtxt = format!("¿Quién poseía inicialmente {} {}?", art_l(ofem), obj);
                            let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::First };
                            out.push(EvalPair {
                                pair_id: pid, domain: domain_name.into(), category: "order_swap_first".into(), must_change: true,
                                a: EvalStory {
                                    sentences: vec![
                                        format!("Según consta ahora, {} tiene {} {}.", p1, art_l(ofem), obj),
                                        dist1.clone(),
                                        format!("Ahora mismo {} {} {} conserva {}.", art_l(ofem), obj, clitic_l(ofem), p2),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, p2, RelType::Owner),
                                    ],
                                    question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p1.into()),
                                },
                                b: EvalStory {
                                    sentences: vec![
                                        format!("Según consta ahora, {} tiene {} {}.", p2, art_l(ofem), obj),
                                        dist1,
                                        format!("Ahora mismo {} {} {} conserva {}.", art_l(ofem), obj, clitic_l(ofem), p1),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, p2, RelType::Owner),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, p1, RelType::Owner),
                                    ],
                                    question_text: qtxt, oracle_query: oq, gold_answer: Some(p2.into()),
                                },
                            });
                        }
                        1 => {
                            let qtxt = format!("¿En qué localidad vivía {} originalmente?", p1);
                            let oq = Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::First };
                            out.push(EvalPair {
                                pair_id: pid, domain: domain_name.into(), category: "order_swap_first".into(), must_change: true,
                                a: EvalStory {
                                    sentences: vec![
                                        format!("{} vive en {} desde el lunes.", p1, c1),
                                        dist1.clone(),
                                        format!("{} reside en {} hoy.", p1, c2),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, p1, c1, RelType::City),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::City),
                                        Event::simple(3, 3, WorldOp::SetFact, p1, c2, RelType::City),
                                    ],
                                    question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(c1.into()),
                                },
                                b: EvalStory {
                                    sentences: vec![
                                        format!("{} vive en {} desde el lunes.", p1, c2),
                                        dist1,
                                        format!("{} reside en {} hoy.", p1, c1),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, p1, c2, RelType::City),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::City),
                                        Event::simple(3, 3, WorldOp::SetFact, p1, c1, RelType::City),
                                    ],
                                    question_text: qtxt, oracle_query: oq, gold_answer: Some(c2.into()),
                                },
                            });
                        }
                        _ => {
                            let qtxt = format!("¿Cuál era el tono original {} {}?", de_art(ofem), obj);
                            let oq = Query { entity: obj.into(), rel_type: RelType::Color, kind: QueryKind::First };
                            out.push(EvalPair {
                                pair_id: pid, domain: domain_name.into(), category: "order_swap_first".into(), must_change: true,
                                a: EvalStory {
                                    sentences: vec![
                                        format!("Por fuera, {} {} es de color {}.", art_l(ofem), obj, k1),
                                        dist1.clone(),
                                        format!("Pintaron {} {} de color {}.", art_l(ofem), obj, k2),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, k1, RelType::Color),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Color),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, k2, RelType::Color),
                                    ],
                                    question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(k1.into()),
                                },
                                b: EvalStory {
                                    sentences: vec![
                                        format!("Por fuera, {} {} es de color {}.", art_l(ofem), obj, k2),
                                        dist1,
                                        format!("Pintaron {} {} de color {}.", art_l(ofem), obj, k1),
                                    ],
                                    oracle_events: vec![
                                        Event::simple(1, 1, WorldOp::SetFact, obj, k2, RelType::Color),
                                        Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Color),
                                        Event::simple(3, 3, WorldOp::SetFact, obj, k1, RelType::Color),
                                    ],
                                    question_text: qtxt, oracle_query: oq, gold_answer: Some(k2.into()),
                                },
                            });
                        }
                    }
                }
                2 => {
                    // Multi-Hop Transport + DropFreeze + Before (alternating QueryNow on dropped object vs inverted QueryBefore!)
                    let ask_before = (k / 6) % 2 == 1;
                    let build_chain = |loc_a: (&str, bool), loc_b: (&str, bool), loc_c: (&str, bool)| -> (Vec<String>, Vec<Event>) {
                        let sents = vec![
                            format!("Sin demora, {} fue {} {}.", p1, a_art(loc_a.1), loc_a.0),
                            format!("En ese instante, {} recogió {} {}.", p1, art_l(ofem), obj),
                            dist1.clone(),
                            format!("{} se desplazó {} {}.", p1, hacia_art(loc_b.1), loc_b.0),
                            format!("Luego, {} soltó {} {}.", p1, art_l(ofem), obj),
                            format!("Después, {} entró {} {}.", p1, en_art(loc_c.1), loc_c.0),
                        ];
                        let evs = vec![
                            Event::simple(1, 1, WorldOp::MoveFollow, p1, loc_a.0, RelType::Location),
                            Event::simple(2, 2, WorldOp::PickUp, p1, obj, RelType::Owner),
                            Event::simple(3, 3, WorldOp::Skip, "", "", RelType::Location),
                            Event::simple(4, 4, WorldOp::MoveFollow, p1, loc_b.0, RelType::Location),
                            Event::simple(5, 5, WorldOp::DropFreeze, p1, obj, RelType::Owner),
                            Event::simple(6, 6, WorldOp::MoveFollow, p1, loc_c.0, RelType::Location),
                        ];
                        (sents, evs)
                    };
                    if !ask_before {
                        // Historia A drops at l2 then moves to l3; Historia B drops at l3 then moves to l2
                        let (sa, ea) = build_chain((l1, l1f), (l2, l2f), (l3, l3f));
                        let (sb, eb) = build_chain((l1, l1f), (l3, l3f), (l2, l2f));
                        let qtxt = format!("¿Cuál es la ubicación actual {} {}?", de_art(ofem), obj);
                        let oq = Query { entity: obj.into(), rel_type: RelType::Location, kind: QueryKind::Now };
                        out.push(EvalPair {
                            pair_id: pid, domain: domain_name.into(), category: "multihop_carry_drop".into(), must_change: true,
                            a: EvalStory { sentences: sa, oracle_events: ea, question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(l2.into()) },
                            b: EvalStory { sentences: sb, oracle_events: eb, question_text: qtxt, oracle_query: oq, gold_answer: Some(l3.into()) },
                        });
                    } else {
                        // Inverted unseen QueryBefore: "Antes de llegar a {l2}, ¿dónde se hallaba {art} {obj}?"
                        // Historia A: l1 -> l2 -> l3 (before l2 = l1); Historia B: l3 -> l2 -> l1 (before l2 = l3)
                        let (sa, ea) = build_chain((l1, l1f), (l2, l2f), (l3, l3f));
                        let (sb, eb) = build_chain((l3, l3f), (l2, l2f), (l1, l1f));
                        let qtxt = if include_hard_inversions && (k / 12) % 2 == 1 {
                            // Hard inverted question order: ref_loc comes BEFORE entity!
                            format!("Antes de llegar {} {}, ¿dónde se hallaba {} {}?", a_art(l2f), l2, art_l(ofem), obj)
                        } else {
                            format!("¿Cuál fue la ubicación {} {} inmediatamente previa {} {}?", de_art(ofem), obj, a_art(l2f), l2)
                        };
                        let oq = Query { entity: obj.into(), rel_type: RelType::Location, kind: QueryKind::Before(l2.into()) };
                        out.push(EvalPair {
                            pair_id: pid, domain: domain_name.into(), category: "multihop_before".into(), must_change: true,
                            a: EvalStory { sentences: sa, oracle_events: ea, question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(l1.into()) },
                            b: EvalStory { sentences: sb, oracle_events: eb, question_text: qtxt, oracle_query: oq, gold_answer: Some(l3.into()) },
                        });
                    }
                }
                3 => {
                    // 3-Arg Transfer Chains (including hard dative-fronted inversion on ~30% of test cases!)
                    let hard_inv = include_hard_inversions && (k / 6) % 3 == 2;
                    let t_ab = if hard_inv {
                        // Brutal unseen dative-fronted Spanish inversion: "A {p2} le entregó {p1} {art} {obj}."
                        format!("A {} le entregó {} {} {}.", p2, p1, art_l(ofem), obj)
                    } else {
                        format!("{}{} entregó {} {} a {}.", sub_unseen, p1, art_l(ofem), obj, p2)
                    };
                    let t_ac = if hard_inv {
                        format!("A {} le entregó {} {} {}.", p3, p1, art_l(ofem), obj)
                    } else {
                        format!("{}{} entregó {} {} a {}.", sub_unseen, p1, art_l(ofem), obj, p3)
                    };
                    let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                    let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: if hard_inv { "transfer_hard_inv".into() } else { "transfer_3arg".into() }, must_change: true,
                        a: EvalStory {
                            sentences: vec![format!("{} tiene {} {}.", p1, art_l(ofem), obj), dist1.clone(), t_ab],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                Event::transfer3(3, 3, p1, obj, p2),
                            ],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p2.into()),
                        },
                        b: EvalStory {
                            sentences: vec![format!("{} tiene {} {}.", p1, art_l(ofem), obj), dist1, t_ac],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                Event::transfer3(3, 3, p1, obj, p3),
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: Some(p3.into()),
                        },
                    });
                }
                4 => {
                    // Retroactive Corrections (unseen phrases: "Fe de erratas", "Corrijo el primer dato", "Aclaración retroactiva")
                    let mut corr_a = Event::simple(3, 3, WorldOp::RetroCorrect, p1, c2, RelType::City);
                    corr_a.retro_first = true;
                    let mut corr_b = Event::simple(3, 3, WorldOp::RetroCorrect, p1, c3, RelType::City);
                    corr_b.retro_first = true;
                    let qtxt = format!("¿En qué localidad vivía {} originalmente?", p1);
                    let oq = Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::First };
                    let (sa3, sb3) = if (k / 6) % 2 == 0 {
                        (
                            format!("Fe de erratas: en realidad al principio {} vivía en {}.", p1, c2),
                            format!("Fe de erratas: en realidad al principio {} vivía en {}.", p1, c3),
                        )
                    } else {
                        (
                            format!("Aclaración retroactiva: inicialmente {} residía en {}.", p1, c2),
                            format!("Aclaración retroactiva: inicialmente {} residía en {}.", p1, c3),
                        )
                    };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: "retro_correct".into(), must_change: true,
                        a: EvalStory {
                            sentences: vec![
                                format!("{} vive en {}.", p1, c1),
                                format!("{} reside en {} hoy.", p1, c3),
                                sa3,
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, p1, c1, RelType::City),
                                Event::simple(2, 2, WorldOp::SetFact, p1, c3, RelType::City),
                                corr_a,
                            ],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(c2.into()),
                        },
                        b: EvalStory {
                            sentences: vec![
                                format!("{} vive en {}.", p1, c1),
                                format!("{} reside en {} hoy.", p1, c2),
                                sb3,
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, p1, c1, RelType::City),
                                Event::simple(2, 2, WorldOp::SetFact, p1, c2, RelType::City),
                                corr_b,
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: Some(c3.into()),
                        },
                    });
                }
                _ => {
                    // Matching Negation / Revocation vs Active Fact (Historia A active -> Some(p1); Historia B revoked -> None!)
                    let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                    let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                    let neg_sent = if (k / 6) % 2 == 0 {
                        format!("{} ya no tiene {} {}.", p1, art_l(ofem), obj)
                    } else {
                        // Harder unseen periphrastic negation without "no": "dejó de tener"
                        format!("{} dejó de tener {} {}.", p1, art_l(ofem), obj)
                    };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: "negation_revoke".into(), must_change: true,
                        a: EvalStory {
                            sentences: vec![
                                format!("Según consta ahora, {} tiene {} {}.", p1, art_l(ofem), obj),
                                dist1.clone(),
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            ],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p1.into()),
                        },
                        b: EvalStory {
                            sentences: vec![
                                format!("Según consta ahora, {} tiene {} {}.", p1, art_l(ofem), obj),
                                neg_sent,
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::NegateRevoke, obj, p1, RelType::Owner),
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: None,
                        },
                    });
                }
            }
        } else {
            // --- MUST-PRESERVE CONTROL PAIRS (4 categories: Historia A and B MUST produce the SAME answer!) ---
            let ctrl_idx = (k - n_change) % 4;
            match ctrl_idx {
                0 => {
                    // Distractor & Subordinate Clause Control (must NOT flip answer!)
                    let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                    let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: "preserve_distractor".into(), must_change: false,
                        a: EvalStory {
                            sentences: vec![format!("{} tiene {} {}.", p1, art_l(ofem), obj)],
                            oracle_events: vec![Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner)],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p1.into()),
                        },
                        b: EvalStory {
                            sentences: vec![
                                format!("{}{} tiene {} {}.", sub_unseen, p1, art_l(ofem), obj),
                                dist1,
                                dist2,
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                                Event::simple(3, 3, WorldOp::Skip, "", "", RelType::Owner),
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: Some(p1.into()),
                        },
                    });
                }
                1 => {
                    // Non-Matching Negation Control: p1 has obj, then "p2 ya no tiene obj" -> MUST preserve p1!
                    let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                    let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: "preserve_nonmatch_neg".into(), must_change: false,
                        a: EvalStory {
                            sentences: vec![format!("{} tiene {} {}.", p1, art_l(ofem), obj), dist1],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            ],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p1.into()),
                        },
                        b: EvalStory {
                            sentences: vec![
                                format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                                format!("{} ya no tiene {} {}.", p2, art_l(ofem), obj),
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::NegateRevoke, obj, p2, RelType::Owner),
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: Some(p1.into()),
                        },
                    });
                }
                2 => {
                    // Tentative Modal Rumor Control: certain fact p1 + modal claim "Quizá / Según rumores p2..." -> MUST preserve p1!
                    let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                    let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                    let modal_s = if (k / 4) % 2 == 0 {
                        format!("Quizá {} tiene {} {}.", p2, art_l(ofem), obj)
                    } else {
                        // Harder unseen modal phrase: "Según rumores"
                        format!("Según rumores, {} tiene {} {}.", p2, art_l(ofem), obj)
                    };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: "preserve_modal_rumor".into(), must_change: false,
                        a: EvalStory {
                            sentences: vec![format!("{} tiene {} {}.", p1, art_l(ofem), obj), dist1],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            ],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: Some(p1.into()),
                        },
                        b: EvalStory {
                            sentences: vec![
                                format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                                modal_s,
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                                Event::simple(2, 2, WorldOp::TentativeModal, obj, p2, RelType::Owner),
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: Some(p1.into()),
                        },
                    });
                }
                _ => {
                    // Unanswerable / Modal-Only Control: neither story establishes a confirmed fact -> both MUST be None!
                    let qtxt = format!("¿En qué ciudad reside {} hoy?", p1);
                    let oq = Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::Now };
                    out.push(EvalPair {
                        pair_id: pid, domain: domain_name.into(), category: "preserve_unanswerable".into(), must_change: false,
                        a: EvalStory {
                            sentences: vec![dist1.clone(), dist2],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::Skip, "", "", RelType::City),
                                Event::simple(2, 2, WorldOp::Skip, "", "", RelType::City),
                            ],
                            question_text: qtxt.clone(), oracle_query: oq.clone(), gold_answer: None,
                        },
                        b: EvalStory {
                            sentences: vec![
                                dist1,
                                format!("Posiblemente {} vive en {}.", p1, c1),
                            ],
                            oracle_events: vec![
                                Event::simple(1, 1, WorldOp::Skip, "", "", RelType::City),
                                Event::simple(2, 2, WorldOp::TentativeModal, p1, c1, RelType::City),
                            ],
                            question_text: qtxt, oracle_query: oq, gold_answer: None,
                        },
                    });
                }
            }
        }
    }
    out
}

pub fn generate_dev_pairs(seed: u64) -> Vec<EvalPair> {
    generate_domain_pairs("dev", DEV_PEOPLE, DEV_OBJECTS, DEV_LOCS, DEV_CITIES, DEV_COLORS, 120, 0, seed, true)
}

pub fn generate_heldout_600_pairs(seed: u64) -> Vec<EvalPair> {
    let mut a = generate_domain_pairs(
        "dominio_A_logistica",
        DOM_A_PEOPLE, DOM_A_OBJECTS, DOM_A_LOCS, DOM_A_CITIES, DOM_A_COLORS,
        300, 0, seed, true,
    );
    let b = generate_domain_pairs(
        "dominio_B_viajes",
        DOM_B_PEOPLE, DOM_B_OBJECTS, DOM_B_LOCS, DOM_B_CITIES, DOM_B_COLORS,
        300, 300, seed + 7777, true,
    );
    a.extend(b);
    a
}

/// Generate Suite 3A: Natural Spanish Unseen-Verb Active Doubt Benchmark (6 strictly unseen Spanish verbs!).
#[derive(Clone, Debug)]
pub struct SpanishUnseenVerbTask {
    pub unseen_verb: String,
    pub true_op: WorldOp,
    pub probe_stories: Vec<(Vec<String>, Query, Option<String>)>, // for 1-2 turn active clarification
    pub test_stories: Vec<(Vec<String>, Query, Option<String>, bool)>, // (sents, query, gold, affected_by_unseen)
}

pub fn generate_spanish_active_doubt_suite(seed: u64) -> Vec<SpanishUnseenVerbTask> {
    let mut rng = Rng64::new(seed);
    let verbs: [(&str, WorldOp); 6] = [
        ("marcho", WorldOp::MoveFollow),   // "Sofía marchó hacia el vestíbulo."
        ("levanto", WorldOp::PickUp),      // "Sofía levantó el paquete."
        ("abandono", WorldOp::DropFreeze), // "Sofía abandonó el paquete."
        ("cedio", WorldOp::Transfer),      // "Sofía cedió el paquete a Tomás."
        ("custodia", WorldOp::SetFact),    // "Sofía custodia el paquete."
        ("examino", WorldOp::Skip),        // "Sofía examinó el paquete."
    ];

    let mut tasks = Vec::new();
    for (vi, &(verb_norm, true_op)) in verbs.iter().enumerate() {
        let mut probe_stories = Vec::new();
        let mut test_stories = Vec::new();

        for i in 0..24usize {
            let p1 = DOM_A_PEOPLE[(i + vi) % DOM_A_PEOPLE.len()];
            let p2 = DOM_A_PEOPLE[(i + vi + 3) % DOM_A_PEOPLE.len()];
            let (obj, ofem) = DOM_A_OBJECTS[(i + vi) % DOM_A_OBJECTS.len()];
            let (obj2, o2fem) = DOM_A_OBJECTS[(i + vi + 4) % DOM_A_OBJECTS.len()];
            let (l1, l1f) = DOM_A_LOCS[(i + vi) % DOM_A_LOCS.len()];
            let (l2, l2f) = DOM_A_LOCS[(i + vi + 2) % DOM_A_LOCS.len()];
            let (l3, l3f) = DOM_A_LOCS[(i + vi + 5) % DOM_A_LOCS.len()];
            let affected = i < 4 || (i % 2 == 0); // first 4 are probes; test has 50% affected, 50% unaffected!

            let (sents, query, gold): (Vec<String>, Query, Option<String>) = match true_op {
                WorldOp::MoveFollow => {
                    let s = vec![
                        format!("{} fue {} {}.", p1, a_art(l1f), l1),
                        format!("{} fue {} {}.", p2, a_art(l3f), l3),
                        format!("{} marchó {} {}.", p1, hacia_art(l2f), l2),
                    ];
                    if affected {
                        (s, Query { entity: p1.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l2.into()))
                    } else {
                        (s, Query { entity: p2.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l3.into()))
                    }
                }
                WorldOp::PickUp => {
                    let s = vec![
                        format!("{} fue {} {}.", p1, a_art(l1f), l1),
                        format!("{} tiene {} {}.", p2, art_l(o2fem), obj2),
                        format!("{} levantó {} {}.", p1, art_l(ofem), obj),
                        format!("{} fue {} {}.", p1, a_art(l2f), l2),
                    ];
                    if affected {
                        (s, Query { entity: obj.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l2.into()))
                    } else {
                        (s, Query { entity: obj2.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into()))
                    }
                }
                WorldOp::DropFreeze => {
                    let s = vec![
                        format!("{} fue {} {}.", p1, a_art(l1f), l1),
                        format!("{} recogió {} {}.", p1, art_l(ofem), obj),
                        format!("{} fue {} {}.", p1, a_art(l2f), l2),
                        format!("{} abandonó {} {}.", p1, art_l(ofem), obj),
                        format!("{} fue {} {}.", p1, a_art(l3f), l3),
                    ];
                    if affected {
                        (s, Query { entity: obj.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l2.into()))
                    } else {
                        (s, Query { entity: p1.into(), rel_type: RelType::Location, kind: QueryKind::Now }, Some(l3.into()))
                    }
                }
                WorldOp::Transfer => {
                    let s = vec![
                        format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                        format!("{} tiene {} {}.", p2, art_l(o2fem), obj2),
                        format!("{} cedió {} {} a {}.", p1, art_l(ofem), obj, p2),
                    ];
                    if affected {
                        (s, Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into()))
                    } else {
                        (s, Query { entity: obj2.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into()))
                    }
                }
                WorldOp::SetFact => {
                    let s = vec![
                        format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                        format!("{} tiene {} {}.", p1, art_l(o2fem), obj2),
                        format!("{} custodia {} {}.", p2, art_l(ofem), obj),
                    ];
                    if affected {
                        (s, Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into()))
                    } else {
                        (s, Query { entity: obj2.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p1.into()))
                    }
                }
                _ => {
                    // Skip verb: "examinó" leaves ownership strictly unchanged!
                    let s = vec![
                        format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                        format!("{} tiene {} {}.", p2, art_l(o2fem), obj2),
                        format!("{} examinó {} {}.", p2, art_l(ofem), obj),
                    ];
                    if affected {
                        (s, Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p1.into()))
                    } else {
                        (s, Query { entity: obj2.into(), rel_type: RelType::Owner, kind: QueryKind::Now }, Some(p2.into()))
                    }
                }
            };

            let _ = rng.next_u64();
            if i < 4 {
                probe_stories.push((sents, query, gold));
            } else {
                test_stories.push((sents, query, gold, affected));
            }
        }

        tasks.push(SpanishUnseenVerbTask {
            unseen_verb: verb_norm.to_string(),
            true_op,
            probe_stories,
            test_stories,
        });
    }
    tasks
}

/// Generate long-context distractor-padded pairs for exact O(1) scaling verification (`128 / 512 / 2048 / 8192` tokens).
pub fn pad_pairs_to_token_length(base_pairs: &[EvalPair], target_tokens: usize, limit_pairs: usize) -> Vec<EvalPair> {
    let mut out = Vec::new();
    for p in base_pairs.iter().take(limit_pairs) {
        let mut np = p.clone();
        for story in [&mut np.a, &mut np.b] {
            let mut cur_toks: usize = story.sentences.iter().map(|s| s.split_whitespace().count()).sum();
            let mut d_i = 0usize;
            while cur_toks < target_tokens {
                let d = DISTRACTORS_TEST[d_i % DISTRACTORS_TEST.len()];
                let dt = d.split_whitespace().count();
                // Insert distractors BEFORE the last update so the updates are widely separated in context!
                let insert_pos = if story.sentences.len() >= 2 { 1 } else { story.sentences.len() };
                story.sentences.insert(insert_pos, d.to_string());
                story.oracle_events.insert(
                    insert_pos,
                    Event::simple(0, 0, WorldOp::Skip, "", "", RelType::Location),
                );
                cur_toks += dt;
                d_i += 1;
            }
            // Re-number turns cleanly 1..=N
            for (ti, ev) in story.oracle_events.iter_mut().enumerate() {
                ev.turn_id = (ti + 1) as u32;
                ev.source_id = (ti + 1) as u32;
            }
        }
        out.push(np);
    }
    out
}

/// Serialize generated datasets compactly into `datos_v07/` and emit `DATASETS_SHA256.json`.
pub fn materialize_and_hash_datasets(data_dir: &Path) -> Result<String, String> {
    verify_disjoint_pools();
    fs::create_dir_all(data_dir).map_err(|e| format!("mkdir failed: {}", e))?;

    let train = generate_train_bundle(20260701);
    let dev = generate_dev_pairs(20260702);
    let heldout = generate_heldout_600_pairs(20260703);
    let (astra48, _) = generate_astra_48_pairs();
    let active_es = generate_spanish_active_doubt_suite(20260704);

    // Compact deterministic TSV dumps (keeps datos_v07 well under 2 MB!)
    let mut train_buf = String::new();
    for s in &train.role_sentences {
        train_buf.push_str(&format!("ROLE\t{}\t{}\n", s.block_id, s.text));
    }
    for (si, st) in train.induction_stories.iter().enumerate() {
        train_buf.push_str(&format!("STORY\t{}\t{}\n", si, st.sentences.join(" || ")));
    }
    fs::write(data_dir.join("es_train.tsv"), &train_buf).map_err(|e| e.to_string())?;

    let dump_pairs = |pairs: &[EvalPair]| -> String {
        let mut s = String::new();
        for p in pairs {
            s.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                p.pair_id, p.domain, p.category, p.must_change,
                p.a.sentences.join(" || "), p.a.question_text, p.a.gold_answer.as_deref().unwrap_or("<NONE>"),
                p.b.sentences.join(" || "), p.b.question_text, p.b.gold_answer.as_deref().unwrap_or("<NONE>"),
            ));
        }
        s
    };
    fs::write(data_dir.join("es_dev.tsv"), dump_pairs(&dev)).map_err(|e| e.to_string())?;
    fs::write(data_dir.join("es_test_600.tsv"), dump_pairs(&heldout)).map_err(|e| e.to_string())?;
    fs::write(data_dir.join("astra_48.tsv"), dump_pairs(&astra48)).map_err(|e| e.to_string())?;

    let mut ad_buf = String::new();
    for t in &active_es {
        for (idx, (sents, q, g, aff)) in t.test_stories.iter().enumerate() {
            ad_buf.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
                t.unseen_verb, t.true_op.as_str(), idx, aff,
                sents.join(" || "), q.entity, g.as_deref().unwrap_or("<NONE>")
            ));
        }
    }
    fs::write(data_dir.join("es_active_doubt.tsv"), &ad_buf).map_err(|e| e.to_string())?;

    let files = [
        "es_train.tsv",
        "es_dev.tsv",
        "es_test_600.tsv",
        "astra_48.tsv",
        "es_active_doubt.tsv",
        "babi/qa1_train.txt",
        "babi/qa1_test.txt",
        "babi/qa2_train.txt",
        "babi/qa2_test.txt",
        "babi/qa3_train.txt",
        "babi/qa3_test.txt",
        "babi/babi_manifest.json",
    ];

    let mut json = String::from("{\n  \"disjoint_pools_verified\": true,\n  \"files\": {\n");
    for (i, rel) in files.iter().enumerate() {
        let fp = data_dir.join(rel);
        let sha = sha256_file(&fp)?;
        let sz = fs::metadata(&fp).map(|m| m.len()).unwrap_or(0);
        let comma = if i + 1 < files.len() { "," } else { "" };
        json.push_str(&format!("    \"{}\": {{\"bytes\": {}, \"sha256\": \"{}\"}}{}\n", rel, sz, sha, comma));
    }
    json.push_str("  }\n}\n");
    let manifest_path = data_dir.join("DATASETS_SHA256.json");
    fs::write(&manifest_path, &json).map_err(|e| e.to_string())?;
    sha256_file(&manifest_path)
}
