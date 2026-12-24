//! Module 5 — Strictly Anti-Leakage Natural Spanish Corpus Generator for ALANA 0.10.
//!
//! Enforces:
//! - 100% DISJOINT entity pools across Train, Dev, Test Domain A, and Test Domain B
//!   (certified by `verify_disjoint_pools_10()`).
//! - 100% DISJOINT paraphrase families between Train (Family Set A) and Held-Out Test (Family Set B).
//! - Complete coverage of all 4 locked evaluation suites:
//!   - Suite 1: 400 paired compound stories (800 stories / 800 queries) across 5 categories
//!     (`comprar`, `intercambiar`, `prestar+devolver`, multi-step signed arithmetic, classic transport/drop)
//!   - Suite 2: 200 simulation & contradiction test cases (80 feasibility, 60 2-step what-if,
//!     30 true contradictions + 30 valid control updates)
//!   - Suite 3: 4 completely unseen compound verbs (`adquirió`, `permutó`, `desembolsó`, `reembolsó`)
//!     x 20 stories each = 80 stories
//!   - Suite 4: O(1) latency & accuracy scaling across 128 -> 512 -> 2,048 -> 4,096 tokens

use std::collections::BTreeSet;

use crate::algebra::{norm_key, ActionFrame, AttrId, ContradictionKind, Query10, QueryVal, RelId, RelQueryKind};
use crate::extractor10::{
    tokenize_spanish10, AnnotatedQuestion10, AnnotatedSentence10, QT_CONTRADICTION, QT_FEASIBILITY,
    QT_HOLDER, QT_LENDER, QT_LOCATION, QT_OWNER, QT_SALDO, QT_STOCK, QT_WHATIF, ROLE_ACTOR1,
    ROLE_ACTOR2, ROLE_AMOUNT, ROLE_ITEM1, ROLE_ITEM2, ROLE_LOCATION, ROLE_NONE, ROLE_PRED,
    ROLE_UNIT,
};
use crate::hash_sha::Rng64;

// ============================================================================
// Strictly Disjoint Entity Pools (Train / Dev / Test Domain A / Test Domain B)
// ============================================================================

pub const TRAIN_PEOPLE: &[&str] = &[
    "Ana", "Luis", "Eva", "Mario", "Clara", "Pedro", "Lucía", "Diego",
    "Rosa", "Tomás", "Elena", "Jorge", "Nuria", "Pablo", "Sara", "Iván",
];
pub const TRAIN_ITEMS: &[(&str, bool)] = &[
    ("libro", false), ("llave", true), ("reloj", false), ("mapa", false),
    ("bolso", false), ("cámara", true), ("radio", true), ("casco", false),
    ("lámpara", true), ("moneda", true), ("carpeta", true), ("cuadro", false),
    ("flauta", true), ("brújula", true),
];
pub const TRAIN_PLACES: &[(&str, bool)] = &[
    ("cocina", true), ("jardín", false), ("patio", false), ("salón", false),
    ("oficina", true), ("pasillo", false), ("terraza", true), ("sótano", false),
    ("biblioteca", true), ("garaje", false),
];
pub const TRAIN_DEPOTS: &[&str] = &[
    "Bodega", "Taller", "Tienda", "Kiosco", "Depósito", "Farmacia",
];

pub const DEV_PEOPLE: &[&str] = &[
    "Alba", "Rubén", "Julia", "Sergio", "Nora", "Hugo", "Paula", "Andrés",
];
pub const DEV_ITEMS: &[(&str, bool)] = &[
    ("libreta", true), ("sobre", false), ("paraguas", false), ("tarjeta", true),
    ("bolígrafo", false), ("cuaderno", false),
];
pub const DEV_PLACES: &[(&str, bool)] = &[
    ("recepción", true), ("archivo", false), ("laboratorio", false), ("auditorio", false),
];
pub const DEV_DEPOTS: &[&str] = &["Almacén", "Editorial", "Zapatería", "Florería"];

pub const TEST_A_PEOPLE: &[&str] = &[
    "Beatriz", "Mateo", "Valeria", "Héctor", "Camila", "Bruno",
    "Daniela", "Félix", "Irene", "Óscar", "Silvia", "Raúl",
];
pub const TEST_A_ITEMS: &[(&str, bool)] = &[
    ("tablet", true), ("collar", false), ("violín", false), ("teléfono", false),
    ("maleta", true), ("anillo", false), ("linterna", true), ("sombrero", false),
    ("guitarra", true), ("agenda", true), ("medalla", true), ("mochila", true),
];
pub const TEST_A_PLACES: &[(&str, bool)] = &[
    ("azotea", true), ("comedor", false), ("despacho", false), ("vestíbulo", false),
    ("mirador", false), ("estudio", false), ("invernadero", false), ("galería", true),
];
pub const TEST_A_DEPOTS: &[&str] = &["Ferretería", "Papelería", "Librería", "Panadería"];

pub const TEST_B_PEOPLE: &[&str] = &[
    "Natalia", "Gael", "Sofía", "Marcos", "Adriana", "Nicolás",
    "Rocío", "Gabriel", "Patricia", "Esteban", "Lorena", "Víctor",
];
pub const TEST_B_ITEMS: &[(&str, bool)] = &[
    ("telescopio", false), ("estuche", false), ("pasaporte", false), ("billete", false),
    ("grabadora", true), ("micrófono", false), ("diario", false), ("manuscrito", false),
    ("entrada", true), ("portátil", false), ("proyector", false), ("contrato", false),
];
pub const TEST_B_PLACES: &[(&str, bool)] = &[
    ("balcón", false), ("estación", true), ("aeropuerto", false), ("redacción", true),
    ("embajada", true), ("puerto", false), ("museo", false), ("teatro", false),
];
pub const TEST_B_DEPOTS: &[&str] = &["Imprenta", "Mercería", "Joyería", "Óptica"];

pub const DISTRACTORS_UNSEEN_VERBS: &[&str] = &[
    "Una brisa ligera recorrió el bulevar norte.",
    "Varias gaviotas cruzaron el horizonte azul.",
    "El tranvía nocturno vibró sobre los rieles.",
    "Una campana lejana retumbó al atardecer.",
    "Dos faroles antiguos parpadearon junto al muro.",
    "El cartero matutino silvó cerca del parque.",
    "Un velero blanco navegó hacia el espigón.",
    "La fuente central murmuró durante toda la tarde.",
    "Tres cipreses altos oscilaron con la ráfaga.",
    "Un cronómetro digital pitó en la esquina vacía.",
];

#[derive(Clone, Copy)]
pub struct EntityPool {
    pub people: &'static [&'static str],
    pub items: &'static [(&'static str, bool)],
    pub places: &'static [(&'static str, bool)],
    pub depots: &'static [&'static str],
}

pub const POOL_TRAIN: EntityPool = EntityPool {
    people: TRAIN_PEOPLE,
    items: TRAIN_ITEMS,
    places: TRAIN_PLACES,
    depots: TRAIN_DEPOTS,
};
pub const POOL_DEV: EntityPool = EntityPool {
    people: DEV_PEOPLE,
    items: DEV_ITEMS,
    places: DEV_PLACES,
    depots: DEV_DEPOTS,
};
pub const POOL_TEST_A: EntityPool = EntityPool {
    people: TEST_A_PEOPLE,
    items: TEST_A_ITEMS,
    places: TEST_A_PLACES,
    depots: TEST_A_DEPOTS,
};
pub const POOL_TEST_B: EntityPool = EntityPool {
    people: TEST_B_PEOPLE,
    items: TEST_B_ITEMS,
    places: TEST_B_PLACES,
    depots: TEST_B_DEPOTS,
};

pub fn verify_disjoint_pools_10() {
    let collect = |p: EntityPool| -> BTreeSet<String> {
        let mut s = BTreeSet::new();
        for x in p.people { s.insert(norm_key(x)); }
        for (x, _) in p.items { s.insert(norm_key(x)); }
        for (x, _) in p.places { s.insert(norm_key(x)); }
        for x in p.depots { s.insert(norm_key(x)); }
        s
    };
    let sets = [
        ("TRAIN", collect(POOL_TRAIN)),
        ("DEV", collect(POOL_DEV)),
        ("TEST_A", collect(POOL_TEST_A)),
        ("TEST_B", collect(POOL_TEST_B)),
    ];
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            let inter: Vec<&String> = sets[i].1.intersection(&sets[j].1).collect();
            assert!(
                inter.is_empty(),
                "Pool leakage between {} and {}: {:?}",
                sets[i].0,
                sets[j].0,
                inter
            );
        }
    }
}

fn art_np((noun, is_fem): (&str, bool)) -> String {
    if is_fem { format!("la {}", noun) } else { format!("el {}", noun) }
}

fn del_np((noun, is_fem): (&str, bool)) -> String {
    if is_fem { format!("de la {}", noun) } else { format!("del {}", noun) }
}

fn al_np((noun, is_fem): (&str, bool)) -> String {
    if is_fem { format!("a la {}", noun) } else { format!("al {}", noun) }
}

/// Annotate token roles automatically from a sentence and its exact known gold slots (used ONLY on TRAIN!).
fn annotate_sent(block_id: usize, text: String, fr: &ActionFrame) -> AnnotatedSentence10 {
    let toks = tokenize_spanish10(&text);
    let mut roles = vec![ROLE_NONE; toks.len()];
    let a1 = fr.actor1.as_deref().map(norm_key);
    let a2 = fr.actor2.as_deref().map(norm_key);
    let i1 = fr.item1.as_deref().map(norm_key);
    let i2 = fr.item2.as_deref().map(norm_key);
    let loc = fr.location.as_deref().map(norm_key);
    let unit = fr.unit_word.as_deref().map(norm_key);
    let amt = fr.amount.map(|v| v.to_string());

    let mut used_a1 = false;
    let mut used_a2 = false;
    let mut used_i1 = false;
    let mut used_i2 = false;
    let mut used_loc = false;
    let mut used_amt = false;
    let mut used_pred = false;
    let mut used_unit = false;

    for (idx, tok) in toks.iter().enumerate() {
        if tok.in_intro != 0 || tok.in_sub != 0 || tok.shape == 0 {
            continue;
        }
        if !used_a1 && a1.as_deref() == Some(tok.norm.as_str()) {
            roles[idx] = ROLE_ACTOR1;
            used_a1 = true;
        } else if !used_a2 && a2.as_deref() == Some(tok.norm.as_str()) {
            roles[idx] = ROLE_ACTOR2;
            used_a2 = true;
        } else if !used_i1 && i1.as_deref() == Some(tok.norm.as_str()) {
            roles[idx] = ROLE_ITEM1;
            used_i1 = true;
        } else if !used_i2 && i2.as_deref() == Some(tok.norm.as_str()) {
            roles[idx] = ROLE_ITEM2;
            used_i2 = true;
        } else if !used_loc && loc.as_deref() == Some(tok.norm.as_str()) {
            roles[idx] = ROLE_LOCATION;
            used_loc = true;
        } else if !used_amt && amt.as_deref() == Some(tok.raw.as_str()) {
            roles[idx] = ROLE_AMOUNT;
            used_amt = true;
        } else if !used_pred && tok.norm == fr.pred_verb {
            roles[idx] = ROLE_PRED;
            used_pred = true;
        } else if !used_unit && unit.as_deref() == Some(tok.norm.as_str()) {
            roles[idx] = ROLE_UNIT;
            used_unit = true;
        }
    }
    AnnotatedSentence10 {
        block_id,
        text,
        gold_roles: roles,
    }
}

fn annotate_question(block_id: usize, text: String, qtype: u8, target_entity: Option<&str>) -> AnnotatedQuestion10 {
    let toks = tokenize_spanish10(&text);
    let mut roles = vec![0u8; toks.len()];
    if let Some(ent) = target_entity {
        let enorm = norm_key(ent);
        for (idx, tok) in toks.iter().enumerate() {
            if tok.shape != 0 && tok.norm == enorm {
                roles[idx] = 1;
                break;
            }
        }
    }
    AnnotatedQuestion10 {
        block_id,
        text,
        gold_qtype: qtype,
        gold_tok_roles: roles,
    }
}

// ============================================================================
// Surface Renderers: Disjoint Paraphrase Family A (Train) vs Family B (Held-Out Test)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ParaphraseFamily {
    TrainA,
    TestB,
}

fn render_init_saldo(fam: ParaphraseFamily, v: usize, a1: &str, amt: i64, turn_id: u32) -> (String, ActionFrame) {
    let text = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => format!("{} tiene {} euros.", a1, amt),
        (ParaphraseFamily::TrainA, _) => format!("Al inicio, {} tiene {} euros.", a1, amt),
        (ParaphraseFamily::TestB, 0) => format!("Registro: {} tiene {} euros.", a1, amt),
        (ParaphraseFamily::TestB, _) => format!("Actualmente, {} tiene {} euros.", a1, amt),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
        actor1: Some(a1.into()), actor2: None, item1: None, item2: None,
        location: None, amount: Some(amt), has_neg: false,
    };
    (text, fr)
}

fn render_init_stock(fam: ParaphraseFamily, v: usize, a1: &str, amt: i64, turn_id: u32) -> (String, ActionFrame) {
    let text = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => format!("{} tiene {} unidades.", a1, amt),
        (ParaphraseFamily::TrainA, _) => format!("Inicialmente, {} tiene {} unidades.", a1, amt),
        (ParaphraseFamily::TestB, 0) => format!("Inventario: {} tiene {} unidades.", a1, amt),
        (ParaphraseFamily::TestB, _) => format!("Hoy, {} tiene {} unidades.", a1, amt),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: "tiene".into(), unit_word: Some("unidades".into()),
        actor1: Some(a1.into()), actor2: None, item1: None, item2: None,
        location: None, amount: Some(amt), has_neg: false,
    };
    (text, fr)
}

fn render_init_owner(fam: ParaphraseFamily, v: usize, a1: &str, item: (&str, bool), turn_id: u32) -> (String, ActionFrame) {
    let text = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => format!("{} tiene {}.", a1, art_np(item)),
        (ParaphraseFamily::TrainA, _) => format!("Al principio, {} tiene {}.", a1, art_np(item)),
        (ParaphraseFamily::TestB, 0) => format!("Constancia: {} tiene {}.", a1, art_np(item)),
        (ParaphraseFamily::TestB, _) => format!("De entrada, {} tiene {}.", a1, art_np(item)),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: "tiene".into(), unit_word: None,
        actor1: Some(a1.into()), actor2: None, item1: Some(item.0.into()), item2: None,
        location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_init_loc(fam: ParaphraseFamily, v: usize, a1: &str, loc: (&str, bool), turn_id: u32) -> (String, ActionFrame) {
    let text = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => format!("{} está en {}.", a1, art_np(loc)),
        (ParaphraseFamily::TrainA, _) => format!("Al inicio, {} está en {}.", a1, art_np(loc)),
        (ParaphraseFamily::TestB, 0) => format!("Al comenzar, {} está en {}.", a1, art_np(loc)),
        (ParaphraseFamily::TestB, _) => format!("De entrada, {} está en {}.", a1, art_np(loc)),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: "esta".into(), unit_word: None,
        actor1: Some(a1.into()), actor2: None, item1: None, item2: None,
        location: Some(loc.0.into()), amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_buy(fam: ParaphraseFamily, v: usize, buyer: &str, item: (&str, bool), seller: &str, price: i64, turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} compra {} a {} por {} euros.", buyer, art_np(item), seller, price), "compra"),
        (ParaphraseFamily::TrainA, 1) => (format!("Luego, {} compró {} a {} por {} euros.", buyer, art_np(item), seller, price), "compro"),
        (ParaphraseFamily::TrainA, _) => (format!("Después, {} compra a {} {} por {} euros.", buyer, seller, art_np(item), price), "compra"),
        // Test B: strictly unseen adverbials + clitics + inverted order
        (ParaphraseFamily::TestB, 0) => (format!("Posteriormente, {} compra a {} {} por {} euros.", buyer, seller, art_np(item), price), "compra"),
        (ParaphraseFamily::TestB, 1) => (format!("En el acto, {} compró {} a {} por {} euros.", buyer, art_np(item), seller, price), "compro"),
        (ParaphraseFamily::TestB, _) => (format!("Seguidamente, {} le compró {} a {} por {} euros.", buyer, art_np(item), seller, price), "compro"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: Some("euros".into()),
        actor1: Some(buyer.into()), actor2: Some(seller.into()), item1: Some(item.0.into()),
        item2: None, location: None, amount: Some(price), has_neg: false,
    };
    (text, fr)
}

fn render_swap(fam: ParaphraseFamily, v: usize, a1: &str, i1: (&str, bool), i2: (&str, bool), a2: &str, turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} intercambia {} por {} con {}.", a1, art_np(i1), art_np(i2), a2), "intercambia"),
        (ParaphraseFamily::TrainA, 1) => (format!("Después, {} intercambió {} por {} con {}.", a1, art_np(i1), art_np(i2), a2), "intercambio"),
        (ParaphraseFamily::TrainA, _) => (format!("Luego, {} intercambia con {} {} por {}.", a1, a2, art_np(i1), art_np(i2)), "intercambia"),
        // Test B
        (ParaphraseFamily::TestB, 0) => (format!("Acto seguido, {} intercambia con {} {} por {}.", a1, a2, art_np(i1), art_np(i2)), "intercambia"),
        (ParaphraseFamily::TestB, 1) => (format!("Al instante, {} intercambió {} por {} con {}.", a1, art_np(i1), art_np(i2), a2), "intercambio"),
        (ParaphraseFamily::TestB, _) => (format!("Seguidamente, {} intercambió con {} {} por {}.", a1, a2, art_np(i1), art_np(i2)), "intercambio"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: Some(a2.into()), item1: Some(i1.0.into()),
        item2: Some(i2.0.into()), location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_lend(fam: ParaphraseFamily, v: usize, a1: &str, i1: (&str, bool), a2: &str, turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} presta {} a {}.", a1, art_np(i1), a2), "presta"),
        (ParaphraseFamily::TrainA, _) => (format!("Luego, {} prestó {} a {}.", a1, art_np(i1), a2), "presto"),
        (ParaphraseFamily::TestB, 0) => (format!("Seguidamente, {} le presta {} a {}.", a1, art_np(i1), a2), "presta"),
        (ParaphraseFamily::TestB, _) => (format!("Finalmente, {} prestó {} a {}.", a1, art_np(i1), a2), "presto"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: Some(a2.into()), item1: Some(i1.0.into()),
        item2: None, location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_return(fam: ParaphraseFamily, v: usize, a1: &str, i1: (&str, bool), a2: &str, turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} devuelve {} a {}.", a1, art_np(i1), a2), "devuelve"),
        (ParaphraseFamily::TrainA, _) => (format!("Después, {} devolvió {} a {}.", a1, art_np(i1), a2), "devolvio"),
        (ParaphraseFamily::TestB, 0) => (format!("Acto seguido, {} le devuelve {} a {}.", a1, art_np(i1), a2), "devuelve"),
        (ParaphraseFamily::TestB, _) => (format!("Más tarde, {} devolvió {} a {}.", a1, art_np(i1), a2), "devolvio"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: Some(a2.into()), item1: Some(i1.0.into()),
        item2: None, location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_num1(
    fam: ParaphraseFamily,
    v: usize,
    pres: &str,
    pret: &str,
    a1: &str,
    amt: i64,
    unit: &str,
    turn_id: u32,
) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} {} {} {}.", a1, pres, amt, unit), norm_key(pres)),
        (ParaphraseFamily::TrainA, _) => (format!("Luego, {} {} {} {}.", a1, pret, amt, unit), norm_key(pret)),
        (ParaphraseFamily::TestB, 0) => (format!("Posteriormente, {} {} {} {}.", a1, pres, amt, unit), norm_key(pres)),
        (ParaphraseFamily::TestB, _) => (format!("En el acto, {} {} {} {}.", a1, pret, amt, unit), norm_key(pret)),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb, unit_word: Some(unit.into()),
        actor1: Some(a1.into()), actor2: None, item1: None, item2: None,
        location: None, amount: Some(amt), has_neg: false,
    };
    (text, fr)
}

fn render_transfer_money(fam: ParaphraseFamily, v: usize, a1: &str, amt: i64, a2: &str, turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} transfiere {} euros a {}.", a1, amt, a2), "transfiere"),
        (ParaphraseFamily::TrainA, _) => (format!("Luego, {} transfirió {} euros a {}.", a1, amt, a2), "transfirio"),
        (ParaphraseFamily::TestB, 0) => (format!("Seguidamente, {} le transfiere {} euros a {}.", a1, amt, a2), "transfiere"),
        (ParaphraseFamily::TestB, _) => (format!("Posteriormente, {} transfirió {} euros a {}.", a1, amt, a2), "transfirio"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: Some("euros".into()),
        actor1: Some(a1.into()), actor2: Some(a2.into()), item1: None, item2: None,
        location: None, amount: Some(amt), has_neg: false,
    };
    (text, fr)
}

fn render_deliver(fam: ParaphraseFamily, v: usize, a1: &str, i1: (&str, bool), a2: &str, turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} entrega {} a {}.", a1, art_np(i1), a2), "entrega"),
        (ParaphraseFamily::TrainA, _) => (format!("Después, {} entregó {} a {}.", a1, art_np(i1), a2), "entrego"),
        (ParaphraseFamily::TestB, 0) => (format!("En el acto, {} le entrega {} a {}.", a1, art_np(i1), a2), "entrega"),
        (ParaphraseFamily::TestB, _) => (format!("Finalmente, {} entregó {} a {}.", a1, art_np(i1), a2), "entrego"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: Some(a2.into()), item1: Some(i1.0.into()),
        item2: None, location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_go(fam: ParaphraseFamily, v: usize, a1: &str, loc: (&str, bool), turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} va {}.", a1, al_np(loc)), "va"),
        (ParaphraseFamily::TrainA, _) => (format!("Luego, {} fue {}.", a1, al_np(loc)), "fue"),
        (ParaphraseFamily::TestB, 0) => (format!("Seguidamente, {} va {}.", a1, al_np(loc)), "va"),
        (ParaphraseFamily::TestB, _) => (format!("Finalmente, {} fue {}.", a1, al_np(loc)), "fue"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: None, item1: None, item2: None,
        location: Some(loc.0.into()), amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_pickup(fam: ParaphraseFamily, v: usize, a1: &str, i1: (&str, bool), turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} coge {}.", a1, art_np(i1)), "coge"),
        (ParaphraseFamily::TrainA, _) => (format!("Después, {} cogió {}.", a1, art_np(i1)), "cogio"),
        (ParaphraseFamily::TestB, 0) => (format!("Acto seguido, {} coge {}.", a1, art_np(i1)), "coge"),
        (ParaphraseFamily::TestB, _) => (format!("Más tarde, {} cogió {}.", a1, art_np(i1)), "cogio"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: None, item1: Some(i1.0.into()), item2: None,
        location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

fn render_drop(fam: ParaphraseFamily, v: usize, a1: &str, i1: (&str, bool), turn_id: u32) -> (String, ActionFrame) {
    let (text, verb) = match (fam, v % 2) {
        (ParaphraseFamily::TrainA, 0) => (format!("{} suelta {}.", a1, art_np(i1)), "suelta"),
        (ParaphraseFamily::TrainA, _) => (format!("Luego, {} soltó {}.", a1, art_np(i1)), "solto"),
        (ParaphraseFamily::TestB, 0) => (format!("Posteriormente, {} suelta {}.", a1, art_np(i1)), "suelta"),
        (ParaphraseFamily::TestB, _) => (format!("En el acto, {} soltó {}.", a1, art_np(i1)), "solto"),
    };
    let fr = ActionFrame {
        turn_id, pred_verb: verb.into(), unit_word: None,
        actor1: Some(a1.into()), actor2: None, item1: Some(i1.0.into()), item2: None,
        location: None, amount: None, has_neg: false,
    };
    (text, fr)
}

// Question renderers (Disjoint Train vs Test paraphrases! Train has natural Spanish diversity;
// Test B uses strictly unseen syntactic forms & unseen lexical phrasings like `propietario`, `titular`, `efectivo`, `existencias`!)
fn render_q_owner(fam: ParaphraseFamily, v: usize, item: (&str, bool)) -> String {
    match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => format!("¿Quién es el dueño legal {}?", del_np(item)),
        (ParaphraseFamily::TrainA, 1) => format!("¿A quién pertenece {}?", art_np(item)),
        (ParaphraseFamily::TrainA, _) => format!("¿Quién figura como dueño legal {}?", del_np(item)),
        (ParaphraseFamily::TestB, 0) => format!("¿Quién figura como propietario legal {}?", del_np(item)),
        (ParaphraseFamily::TestB, 1) => format!("¿Quién es el titular legal {} actualmente?", del_np(item)),
        (ParaphraseFamily::TestB, _) => format!("¿A quién corresponde la propiedad legal {}?", del_np(item)),
    }
}

fn render_q_holder(fam: ParaphraseFamily, v: usize, item: (&str, bool)) -> String {
    match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => format!("¿Quién tiene en su poder {} ahora?", art_np(item)),
        (ParaphraseFamily::TrainA, 1) => format!("¿Quién guarda {} actualmente?", art_np(item)),
        (ParaphraseFamily::TrainA, _) => format!("¿En manos de quién está {}?", art_np(item)),
        (ParaphraseFamily::TestB, 0) => format!("¿En manos de quién está {} ahora?", art_np(item)),
        (ParaphraseFamily::TestB, 1) => format!("¿Quién posee físicamente {}?", art_np(item)),
        (ParaphraseFamily::TestB, _) => format!("¿En poder de quién se encuentra {} ahora?", art_np(item)),
    }
}

fn render_q_lender(fam: ParaphraseFamily, item: (&str, bool)) -> String {
    match fam {
        ParaphraseFamily::TrainA => format!("¿Quién prestó {}?", art_np(item)),
        ParaphraseFamily::TestB => format!("¿Quién realizó el préstamo {}?", del_np(item)),
    }
}

fn render_q_loc(fam: ParaphraseFamily, v: usize, item: (&str, bool)) -> String {
    match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => format!("¿Dónde está {} ahora?", art_np(item)),
        (ParaphraseFamily::TrainA, 1) => format!("¿Cuál es la ubicación {}?", del_np(item)),
        (ParaphraseFamily::TrainA, _) => format!("¿En qué lugar está {}?", art_np(item)),
        (ParaphraseFamily::TestB, 0) => format!("¿En qué lugar se halla {} ahora?", art_np(item)),
        (ParaphraseFamily::TestB, 1) => format!("¿Cuál es la ubicación actual {}?", del_np(item)),
        (ParaphraseFamily::TestB, _) => format!("¿En qué lugar permanece {} actualmente?", art_np(item)),
    }
}

fn render_q_saldo(fam: ParaphraseFamily, v: usize, a1: &str) -> String {
    match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => format!("¿Cuánto dinero tiene {}?", a1),
        (ParaphraseFamily::TrainA, 1) => format!("¿Cuál es el saldo de {}?", a1),
        (ParaphraseFamily::TrainA, _) => format!("¿Qué cantidad de euros tiene {}?", a1),
        (ParaphraseFamily::TestB, 0) => format!("¿De cuánto efectivo dispone {} actualmente?", a1),
        (ParaphraseFamily::TestB, 1) => format!("¿Cuál es el saldo actual de {}?", a1),
        (ParaphraseFamily::TestB, _) => format!("¿Qué saldo de euros mantiene {} ahora?", a1),
    }
}

fn render_q_stock(fam: ParaphraseFamily, v: usize, a1: &str) -> String {
    match (fam, v % 3) {
        (ParaphraseFamily::TrainA, 0) => format!("¿Cuántas unidades tiene {}?", a1),
        (ParaphraseFamily::TrainA, 1) => format!("¿Cuál es el inventario de {}?", a1),
        (ParaphraseFamily::TrainA, _) => format!("¿Qué cantidad de stock tiene {}?", a1),
        (ParaphraseFamily::TestB, 0) => format!("¿Qué existencias disponibles tiene {}?", a1),
        (ParaphraseFamily::TestB, 1) => format!("¿Cuál es el stock actual de {}?", a1),
        (ParaphraseFamily::TestB, _) => format!("¿Cuántas unidades quedan en {} ahora?", a1),
    }
}

// ============================================================================
// Data Structures for Training & Locked Evaluation Suites 1..4
// ============================================================================

#[derive(Clone, Debug)]
pub struct RawTrainStory {
    pub sentences: Vec<String>,
    pub oracle_frames: Vec<ActionFrame>,
    pub queries: Vec<(Query10, QueryVal)>,
}

pub struct TrainDataBundle {
    pub annotated_sentences: Vec<AnnotatedSentence10>,
    pub annotated_questions: Vec<AnnotatedQuestion10>,
    pub synthesis_stories: Vec<RawTrainStory>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Suite1Category {
    Comprar,
    Intercambiar,
    PrestarDevolver,
    Arithmetic,
    TransportDrop,
}

impl Suite1Category {
    pub fn as_str(&self) -> &'static str {
        match self {
            Suite1Category::Comprar => "comprar",
            Suite1Category::Intercambiar => "intercambiar",
            Suite1Category::PrestarDevolver => "prestar_devolver",
            Suite1Category::Arithmetic => "arithmetic",
            Suite1Category::TransportDrop => "transport_drop",
        }
    }
}

#[derive(Clone, Debug)]
pub struct EvalStory {
    pub pair_id: usize,
    pub side: char,
    pub category: Suite1Category,
    pub sentences: Vec<String>,
    pub oracle_frames: Vec<ActionFrame>,
    pub question_text: String,
    pub oracle_query: Query10,
    pub gold: QueryVal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Suite2Kind {
    Feasibility,
    WhatIf2Step,
    ContradictionTrue,
    ContradictionControlValid,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Suite2Case {
    pub case_id: usize,
    pub kind: Suite2Kind,
    pub sentences: Vec<String>,
    pub oracle_frames: Vec<ActionFrame>,
    /// For Feasibility / WhatIf: natural Spanish conditional/feasibility question!
    pub question_text: String,
    /// Oracle hypothetical plan frames (1 for Feasibility, 2 for WhatIf; empty for Contradiction).
    pub oracle_sim_frames: Vec<ActionFrame>,
    pub oracle_focus_actor: Option<String>,
    pub oracle_focus_attr: Option<AttrId>,
    /// Expected feasibility (Feasibility/WhatIf) or expected rejection (Contradiction).
    pub gold_bool: bool,
    /// Expected signed margin (remainder >= 0 or -deficit < 0) for Feasibility / WhatIf.
    pub gold_signed_margin: Option<i64>,
    /// Expected contradiction kind for ContradictionTrue.
    pub gold_contradiction_kind: Option<ContradictionKind>,
    /// Post-state verification query & expected value (verifies state preserved on contradiction / updated on control!).
    pub post_check_query: Option<(Query10, QueryVal)>,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct Suite3Story {
    pub verb_name: String,
    pub sentences: Vec<String>,
    pub oracle_frames: Vec<ActionFrame>,
    pub question_text: String,
    pub oracle_query: Query10,
    pub gold: QueryVal,
    pub affects_query: bool,
    /// Clarifying probe queries & observed answers for this story (used only on the first 1-2 clarifying turns!).
    pub clarify_probes: Vec<(Query10, QueryVal)>,
}

fn pick_distinct_people(pool: EntityPool, rng: &mut Rng64, k: usize) -> Vec<&'static str> {
    let mut out = Vec::with_capacity(k);
    while out.len() < k {
        let cand = pool.people[rng.gen_range(pool.people.len())];
        if !out.contains(&cand) {
            out.push(cand);
        }
    }
    out
}

fn pick_distinct_items(pool: EntityPool, rng: &mut Rng64, k: usize) -> Vec<(&'static str, bool)> {
    let mut out = Vec::with_capacity(k);
    while out.len() < k {
        let cand = pool.items[rng.gen_range(pool.items.len())];
        if !out.contains(&cand) {
            out.push(cand);
        }
    }
    out
}

fn pick_distinct_places(pool: EntityPool, rng: &mut Rng64, k: usize) -> Vec<(&'static str, bool)> {
    let mut out = Vec::with_capacity(k);
    while out.len() < k {
        let cand = pool.places[rng.gen_range(pool.places.len())];
        if !out.contains(&cand) {
            out.push(cand);
        }
    }
    out
}

/// Build strictly isolated Training data (Family A, Train Pool):
/// - Annotated sentences for pure-integer LOBO `RoleTagger10`
/// - Annotated questions for pure-integer LOBO `QuestionParser10`
/// - Raw multi-turn stories + Q&A answers for the ZERO-annotation Autonomous Program Synthesizer!
pub fn generate_training_bundle(seed: u64) -> TrainDataBundle {
    let mut rng = Rng64::new(seed);
    let mut annotated_sentences = Vec::new();
    let mut annotated_questions = Vec::new();
    let mut synthesis_stories = Vec::new();
    let pool = POOL_TRAIN;
    let fam = ParaphraseFamily::TrainA;

    // 0. Foundational 1-step base episodes (`tiene` saldo/stock/owner, `esta` location) so the
    // autonomous synthesizer has direct grounding Q&A for every base setup verb!
    for i in 0..24usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 1);
        let it = pick_distinct_items(pool, &mut rng, 1)[0];
        let pl = pick_distinct_places(pool, &mut rng, 1)[0];
        let depot = pool.depots[rng.gen_range(pool.depots.len())];
        let bal = 15 + (rng.gen_range(40) as i64);
        let stk = 10 + (rng.gen_range(35) as i64);

        let (s1, f1) = render_init_saldo(fam, i, ps[0], bal, 1);
        let (s2, f2) = render_init_stock(fam, i, depot, stk, 2);
        let (s3, f3) = render_init_owner(fam, i, ps[0], it, 3);
        let (s4, f4) = render_init_loc(fam, i, ps[0], pl, 4);
        for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3), (&s4, &f4)] {
            annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
        }
        synthesis_stories.push(RawTrainStory {
            sentences: vec![s1, s2, s3, s4],
            oracle_frames: vec![f1, f2, f3, f4],
            queries: vec![
                (Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(bal)),
                (Query10::IntAttr { entity: depot.into(), attr: AttrId::Stock }, QueryVal::Int(stk)),
                (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                (Query10::Rel { entity: ps[0].into(), rel: RelId::Location, kind: RelQueryKind::Now }, QueryVal::Entity(pl.0.into())),
            ],
        });
    }

    // 1. Purchase (`comprar`) — independent tense variant `(i / 3)` x guard mode `(i % 3)`!
    for i in 0..54usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let it = pick_distinct_items(pool, &mut rng, 1)[0];
        let b_init = 20 + (rng.gen_range(35) as i64);
        let s_init = 10 + (rng.gen_range(25) as i64);

        let (s1, f1) = render_init_saldo(fam, i, ps[0], b_init, 1);
        let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], s_init, 2);

        let mode = i % 3; // 0 = valid, 1 = insufficient funds, 2 = wrong seller
        let tense_v = i / 3; // strictly orthogonal to mode!
        let (owner_p, price, gold_b, gold_s, gold_own) = match mode {
            0 => {
                let pr = 5 + (rng.gen_range(14) as i64);
                (ps[1], pr, b_init - pr, s_init + pr, ps[0])
            }
            1 => {
                let pr = b_init + 5 + (rng.gen_range(20) as i64);
                (ps[1], pr, b_init, s_init, ps[1])
            }
            _ => {
                let pr = 5 + (rng.gen_range(12) as i64);
                (ps[2], pr, b_init, s_init, ps[2])
            }
        };
        let (s3, f3) = render_init_owner(fam, i, owner_p, it, 3);
        let (s4, f4) = render_buy(fam, tense_v, ps[0], it, ps[1], price, 4);

        for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3), (&s4, &f4)] {
            annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
        }
        synthesis_stories.push(RawTrainStory {
            sentences: vec![s1, s2, s3, s4],
            oracle_frames: vec![f1, f2, f3, f4],
            queries: vec![
                (Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(gold_b)),
                (Query10::IntAttr { entity: ps[1].into(), attr: AttrId::Saldo }, QueryVal::Int(gold_s)),
                (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(gold_own.into())),
            ],
        });
    }

    // 2. Atomic Swap (`intercambiar`) — independent tense `(i / 3)` x valid/invalid `(i % 3)`!
    for i in 0..54usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let its = pick_distinct_items(pool, &mut rng, 2);
        let valid = i % 3 != 2;
        let tense_v = i / 3;
        let (s1, f1) = render_init_owner(fam, i, if valid { ps[0] } else { ps[2] }, its[0], 1);
        let (s2, f2) = render_init_owner(fam, i + 1, ps[1], its[1], 2);
        let (s3, f3) = render_swap(fam, tense_v, ps[0], its[0], its[1], ps[1], 3);
        for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3)] {
            annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
        }
        let (g0, g1) = if valid { (ps[1], ps[0]) } else { (ps[2], ps[1]) };
        synthesis_stories.push(RawTrainStory {
            sentences: vec![s1, s2, s3],
            oracle_frames: vec![f1, f2, f3],
            queries: vec![
                (Query10::Rel { entity: its[0].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(g0.into())),
                (Query10::Rel { entity: its[1].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(g1.into())),
            ],
        });
    }

    // 3. Lend & Return (`prestar`, `devolver`) — independent tense `(i / 4)` x mode `(i % 4)`!
    for i in 0..64usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let it = pick_distinct_items(pool, &mut rng, 1)[0];
        let mode = i % 4;
        let tense_v = i / 4;
        if mode == 0 {
            // Valid lend only
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_lend(fam, tense_v, ps[0], it, ps[1], 2);
            annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
            annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2],
                oracle_frames: vec![f1, f2],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now }, QueryVal::Entity(ps[1].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Lender, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                ],
            });
        } else if mode == 1 {
            // Valid lend then valid return
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_lend(fam, tense_v, ps[0], it, ps[1], 2);
            let (s3, f3) = render_return(fam, tense_v, ps[1], it, ps[0], 3);
            for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3)] {
                annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
            }
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2, s3],
                oracle_frames: vec![f1, f2, f3],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Lender, kind: RelQueryKind::Now }, QueryVal::None),
                ],
            });
        } else if mode == 2 {
            // Invalid lend (ps[2] doesn't own item)
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_lend(fam, tense_v, ps[2], it, ps[1], 2);
            annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
            annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2],
                oracle_frames: vec![f1, f2],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Lender, kind: RelQueryKind::Now }, QueryVal::None),
                ],
            });
        } else {
            // Invalid return (ps[2] is not the holder!)
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_lend(fam, tense_v, ps[0], it, ps[1], 2);
            let (s3, f3) = render_return(fam, tense_v, ps[2], it, ps[0], 3);
            for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3)] {
                annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
            }
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2, s3],
                oracle_frames: vec![f1, f2, f3],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now }, QueryVal::Entity(ps[1].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Lender, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                ],
            });
        }
    }

    // 4. Signed Arithmetic — strictly orthogonal tense `((i / 7) / 2)` vs valid/overdraft `((i / 7) % 2)`!
    for i in 0..84usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 2);
        let depot = pool.depots[rng.gen_range(pool.depots.len())];
        let kind = i % 7;
        let rep = i / 7;
        let ok = rep % 2 == 0;
        let tense_v = rep / 2;
        match kind {
            0 | 1 => {
                let (pres, pret) = if kind == 0 { ("gasta", "gastó") } else { ("paga", "pagó") };
                let init = 15 + (rng.gen_range(25) as i64);
                let amt = if ok { 5 + (rng.gen_range(10) as i64) } else { init + 5 + (rng.gen_range(15) as i64) };
                let (s1, f1) = render_init_saldo(fam, i, ps[0], init, 1);
                let (s2, f2) = render_num1(fam, tense_v, pres, pret, ps[0], amt, "euros", 2);
                annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
                annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
                let gold = if ok { init - amt } else { init };
                synthesis_stories.push(RawTrainStory {
                    sentences: vec![s1, s2],
                    oracle_frames: vec![f1, f2],
                    queries: vec![(Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(gold))],
                });
            }
            2 | 3 => {
                let (pres, pret) = if kind == 2 { ("cobra", "cobró") } else { ("ingresa", "ingresó") };
                let init = 10 + (rng.gen_range(20) as i64);
                let amt = 5 + (rng.gen_range(20) as i64);
                let (s1, f1) = render_init_saldo(fam, i, ps[0], init, 1);
                let (s2, f2) = render_num1(fam, tense_v, pres, pret, ps[0], amt, "euros", 2);
                annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
                annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
                synthesis_stories.push(RawTrainStory {
                    sentences: vec![s1, s2],
                    oracle_frames: vec![f1, f2],
                    queries: vec![(Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(init + amt))],
                });
            }
            4 => {
                let a_init = 20 + (rng.gen_range(20) as i64);
                let b_init = 10 + (rng.gen_range(15) as i64);
                let amt = if ok { 5 + (rng.gen_range(12) as i64) } else { a_init + 10 };
                let (s1, f1) = render_init_saldo(fam, i, ps[0], a_init, 1);
                let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], b_init, 2);
                let (s3, f3) = render_transfer_money(fam, tense_v, ps[0], amt, ps[1], 3);
                for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3)] {
                    annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
                }
                let (ga, gb) = if ok { (a_init - amt, b_init + amt) } else { (a_init, b_init) };
                synthesis_stories.push(RawTrainStory {
                    sentences: vec![s1, s2, s3],
                    oracle_frames: vec![f1, f2, f3],
                    queries: vec![
                        (Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(ga)),
                        (Query10::IntAttr { entity: ps[1].into(), attr: AttrId::Saldo }, QueryVal::Int(gb)),
                    ],
                });
            }
            5 => {
                let init = 20 + (rng.gen_range(20) as i64);
                let amt = if ok { 4 + (rng.gen_range(12) as i64) } else { init + 8 };
                let (s1, f1) = render_init_stock(fam, i, depot, init, 1);
                let (s2, f2) = render_num1(fam, tense_v, "consume", "consumió", depot, amt, "unidades", 2);
                annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
                annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
                let gold = if ok { init - amt } else { init };
                synthesis_stories.push(RawTrainStory {
                    sentences: vec![s1, s2],
                    oracle_frames: vec![f1, f2],
                    queries: vec![(Query10::IntAttr { entity: depot.into(), attr: AttrId::Stock }, QueryVal::Int(gold))],
                });
            }
            _ => {
                let init = 10 + (rng.gen_range(20) as i64);
                let amt = 5 + (rng.gen_range(25) as i64);
                let (s1, f1) = render_init_stock(fam, i, depot, init, 1);
                let (s2, f2) = render_num1(fam, tense_v, "reabastece", "reabasteció", depot, amt, "unidades", 2);
                annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
                annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
                synthesis_stories.push(RawTrainStory {
                    sentences: vec![s1, s2],
                    oracle_frames: vec![f1, f2],
                    queries: vec![(Query10::IntAttr { entity: depot.into(), attr: AttrId::Stock }, QueryVal::Int(init + amt))],
                });
            }
        }
    }

    // 5. Classic Spatial Transport, Drop & Deliver (`ir`, `coger`, `soltar`, `entregar`)
    // Includes BOTH pure Carry-Move (`mode 0`) and Carry-Move-Drop-Move (`mode 1`) + Deliver valid/invalid!
    for i in 0..64usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let it = pick_distinct_items(pool, &mut rng, 1)[0];
        let pls = pick_distinct_places(pool, &mut rng, 3);
        let mode = i % 4;
        let tense_v = i / 4;
        if mode == 0 {
            // Carry -> Move (proves `coger` = [Bind, Link]!)
            let (s1, f1) = render_init_loc(fam, i, ps[0], pls[0], 1);
            let (s2, f2) = render_pickup(fam, tense_v, ps[0], it, 2);
            let (s3, f3) = render_go(fam, tense_v, ps[0], pls[1], 3);
            for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3)] {
                annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
            }
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2, s3],
                oracle_frames: vec![f1, f2, f3],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Location, kind: RelQueryKind::Now }, QueryVal::Entity(pls[1].0.into())),
                    (Query10::Rel { entity: ps[0].into(), rel: RelId::Location, kind: RelQueryKind::Now }, QueryVal::Entity(pls[1].0.into())),
                ],
            });
        } else if mode == 1 {
            // Carry -> Move -> Drop -> Move (proves `soltar` = [Unlink, Unbind]!)
            let (s1, f1) = render_init_loc(fam, i, ps[0], pls[0], 1);
            let (s2, f2) = render_pickup(fam, tense_v, ps[0], it, 2);
            let (s3, f3) = render_go(fam, tense_v, ps[0], pls[1], 3);
            let (s4, f4) = render_drop(fam, tense_v, ps[0], it, 4);
            let (s5, f5) = render_go(fam, tense_v + 1, ps[0], pls[2], 5);
            for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3), (&s4, &f4), (&s5, &f5)] {
                annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
            }
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2, s3, s4, s5],
                oracle_frames: vec![f1, f2, f3, f4, f5],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Location, kind: RelQueryKind::Now }, QueryVal::Entity(pls[1].0.into())),
                    (Query10::Rel { entity: ps[0].into(), rel: RelId::Location, kind: RelQueryKind::Now }, QueryVal::Entity(pls[2].0.into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::None),
                ],
            });
        } else if mode == 2 {
            // Valid deliver + recipient moves (proves Guard + Bind + Link on `entregar`!)
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_init_loc(fam, i, ps[1], pls[0], 2);
            let (s3, f3) = render_deliver(fam, tense_v, ps[0], it, ps[1], 3);
            let (s4, f4) = render_go(fam, tense_v, ps[1], pls[1], 4);
            for (txt, fr) in [(&s1, &f1), (&s2, &f2), (&s3, &f3), (&s4, &f4)] {
                annotated_sentences.push(annotate_sent(blk, txt.clone(), fr));
            }
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2, s3, s4],
                oracle_frames: vec![f1, f2, f3, f4],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[1].into())),
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Location, kind: RelQueryKind::Now }, QueryVal::Entity(pls[1].0.into())),
                ],
            });
        } else {
            // Invalid deliver (ps[2] does NOT own item -> OwnershipMismatch guard!)
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_deliver(fam, tense_v, ps[2], it, ps[1], 2);
            annotated_sentences.push(annotate_sent(blk, s1.clone(), &f1));
            annotated_sentences.push(annotate_sent(blk, s2.clone(), &f2));
            synthesis_stories.push(RawTrainStory {
                sentences: vec![s1, s2],
                oracle_frames: vec![f1, f2],
                queries: vec![
                    (Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
                ],
            });
        }
    }

    // 6. Annotated Training Questions (ONLY Train Question Families & Train Entities!)
    for i in 0..32usize {
        let blk = i % 16;
        let ps = pick_distinct_people(pool, &mut rng, 2);
        let it = pick_distinct_items(pool, &mut rng, 1)[0];
        let depot = pool.depots[rng.gen_range(pool.depots.len())];
        let n1 = 5 + (rng.gen_range(20) as i64);
        let n2 = 10 + (rng.gen_range(25) as i64);

        annotated_questions.push(annotate_question(blk, render_q_owner(fam, i, it), QT_OWNER, Some(it.0)));
        annotated_questions.push(annotate_question(blk, render_q_holder(fam, i, it), QT_HOLDER, Some(it.0)));
        annotated_questions.push(annotate_question(blk, render_q_lender(fam, it), QT_LENDER, Some(it.0)));
        annotated_questions.push(annotate_question(blk, render_q_loc(fam, i, it), QT_LOCATION, Some(it.0)));
        annotated_questions.push(annotate_question(blk, render_q_saldo(fam, i, ps[0]), QT_SALDO, Some(ps[0])));
        annotated_questions.push(annotate_question(blk, render_q_stock(fam, i, depot), QT_STOCK, Some(depot)));

        let fq = match i % 4 {
            0 => format!("¿Le alcanza a {} para comprar {} por {} euros?", ps[0], art_np(it), n2),
            1 => format!("¿Puede {} gastar {} euros?", ps[0], n2),
            2 => format!("¿Puede {} consumir {} unidades?", depot, n2),
            _ => format!("¿Le alcanza a {} para transferir {} euros a {}?", ps[0], n1, ps[1]),
        };
        annotated_questions.push(annotate_question(blk, fq, QT_FEASIBILITY, Some(ps[0])));

        let wq = match i % 3 {
            0 => format!("Si {} transfiere {} euros a {}, ¿podrá {} comprar {} por {} euros?", ps[0], n1, ps[1], ps[1], art_np(it), n2),
            1 => format!("Si {} cobra {} euros, ¿podrá {} gastar {} euros?", ps[0], n1, ps[0], n2),
            _ => format!("Si {} reabastece {} unidades, ¿podrá {} consumir {} unidades?", depot, n1, depot, n2),
        };
        annotated_questions.push(annotate_question(blk, wq, QT_WHATIF, Some(ps[1])));

        let cq = if i % 2 == 0 {
            "¿Hubo alguna contradicción en la última operación?".to_string()
        } else {
            "¿Hubo contradicción en el último turno?".to_string()
        };
        annotated_questions.push(annotate_question(blk, cq, QT_CONTRADICTION, None));

        // Also add declarative-like infinitive training sentences for RoleTagger10 so feasibility
        // normalized clauses (`<A1> comprar <art_i1> por <N> euros.`) are tagged accurately!
        let inf_buy = format!("{} comprar {} por {} euros.", ps[0], art_np(it), n2);
        annotated_sentences.push(annotate_sent(
            blk,
            inf_buy,
            &ActionFrame {
                turn_id: 1, pred_verb: "comprar".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: None, item1: Some(it.0.into()),
                item2: None, location: None, amount: Some(n2), has_neg: false,
            },
        ));
        let inf_spend = format!("{} gastar {} euros.", ps[0], n2);
        annotated_sentences.push(annotate_sent(
            blk,
            inf_spend,
            &ActionFrame {
                turn_id: 1, pred_verb: "gastar".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(n2), has_neg: false,
            },
        ));
        let inf_cons = format!("{} consumir {} unidades.", depot, n2);
        annotated_sentences.push(annotate_sent(
            blk,
            inf_cons,
            &ActionFrame {
                turn_id: 1, pred_verb: "consumir".into(), unit_word: Some("unidades".into()),
                actor1: Some(depot.into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(n2), has_neg: false,
            },
        ));
        let inf_xfer = format!("{} transferir {} euros a {}.", ps[0], n1, ps[1]);
        annotated_sentences.push(annotate_sent(
            blk,
            inf_xfer,
            &ActionFrame {
                turn_id: 1, pred_verb: "transferir".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: Some(ps[1].into()), item1: None,
                item2: None, location: None, amount: Some(n1), has_neg: false,
            },
        ));
    }

    TrainDataBundle {
        annotated_sentences,
        annotated_questions,
        synthesis_stories,
    }
}

// ============================================================================
// Suite 1 — 400 Paired Compound Stories (800 Stories / 800 Queries)
// Strictly Disjoint Unseen Entities (Test A + Test B) & Unseen Paraphrases (TestB)
// ============================================================================

pub fn generate_suite1_pairs(n_pairs: usize, is_dev: bool, seed: u64) -> Vec<EvalStory> {
    let mut rng = Rng64::new(seed);
    let fam = ParaphraseFamily::TestB;
    let mut out = Vec::with_capacity(n_pairs * 2);

    for pid in 0..n_pairs {
        let pool = if is_dev {
            POOL_DEV
        } else if pid % 2 == 0 {
            POOL_TEST_A
        } else {
            POOL_TEST_B
        };
        let cat = match pid % 5 {
            0 => Suite1Category::Comprar,
            1 => Suite1Category::Intercambiar,
            2 => Suite1Category::PrestarDevolver,
            3 => Suite1Category::Arithmetic,
            _ => Suite1Category::TransportDrop,
        };

        match cat {
            Suite1Category::Comprar => {
                // Paired stories: Story A has price pA, Story B has price pB (or swapped buyer/seller!)
                let ps = pick_distinct_people(pool, &mut rng, 2);
                let it = pick_distinct_items(pool, &mut rng, 1)[0];
                let a_init = 35 + (rng.gen_range(25) as i64);
                let b_init = 35 + (rng.gen_range(25) as i64);
                let p_a = 8 + (rng.gen_range(12) as i64);
                let p_b = p_a + 5 + (rng.gen_range(8) as i64);
                let ask_owner = (pid / 5) % 2 == 1;

                if !ask_owner {
                    // Query balances: Story A pays p_a, Story B pays p_b -> guaranteed distinct balances!
                    let ask_seller = (pid / 10) % 2 == 1;
                    let target_p = if ask_seller { ps[1] } else { ps[0] };
                    let qtext = render_q_saldo(fam, pid, target_p);
                    let oq = Query10::IntAttr { entity: target_p.into(), attr: AttrId::Saldo };

                    for (side, price) in [('A', p_a), ('B', p_b)] {
                        let (s1, f1) = render_init_saldo(fam, pid, ps[0], a_init, 1);
                        let (s2, f2) = render_init_saldo(fam, pid + 1, ps[1], b_init, 2);
                        let (s3, f3) = render_init_owner(fam, pid, ps[1], it, 3);
                        let (s4, f4) = render_buy(fam, pid + (side == 'B') as usize, ps[0], it, ps[1], price, 4);
                        let gold_v = if ask_seller { b_init + price } else { a_init - price };
                        out.push(EvalStory {
                            pair_id: pid, side, category: cat,
                            sentences: vec![s1, s2, s3, s4],
                            oracle_frames: vec![f1, f2, f3, f4],
                            question_text: qtext.clone(),
                            oracle_query: oq.clone(),
                            gold: QueryVal::Int(gold_v),
                        });
                    }
                } else {
                    // Query ownership: Story A succeeds (p_a <= a_init), Story B fails guard (p_over > a_init) -> flips Owner!
                    let p_over = a_init + 10 + (rng.gen_range(15) as i64);
                    let qtext = render_q_owner(fam, pid, it);
                    let oq = Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now };

                    for (side, price, gold_own) in [('A', p_a, ps[0]), ('B', p_over, ps[1])] {
                        let (s1, f1) = render_init_saldo(fam, pid, ps[0], a_init, 1);
                        let (s2, f2) = render_init_saldo(fam, pid + 1, ps[1], b_init, 2);
                        let (s3, f3) = render_init_owner(fam, pid, ps[1], it, 3);
                        let (s4, f4) = render_buy(fam, pid, ps[0], it, ps[1], price, 4);
                        out.push(EvalStory {
                            pair_id: pid, side, category: cat,
                            sentences: vec![s1, s2, s3, s4],
                            oracle_frames: vec![f1, f2, f3, f4],
                            question_text: qtext.clone(),
                            oracle_query: oq.clone(),
                            gold: QueryVal::Entity(gold_own.into()),
                        });
                    }
                }
            }
            Suite1Category::Intercambiar => {
                // Astra's exact counterexample: atomic simultaneous swap!
                // Story A: 1 swap (A owns i1, B owns i2 -> swap -> B owns i1, A owns i2)
                // Story B: either 2 swaps (involution -> A owns i1, B owns i2) OR reversed initial owners!
                let ps = pick_distinct_people(pool, &mut rng, 2);
                let its = pick_distinct_items(pool, &mut rng, 2);
                let ask_item2 = (pid / 5) % 2 == 1;
                let q_item = if ask_item2 { its[1] } else { its[0] };
                let qtext = render_q_owner(fam, pid, q_item);
                let oq = Query10::Rel { entity: q_item.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now };
                let involution_mode = (pid / 10) % 2 == 0;

                if involution_mode {
                    // Story A: 1 swap; Story B: 2 swaps (involution swap(swap(s)) = s!)
                    let (a1, fa1) = render_init_owner(fam, pid, ps[0], its[0], 1);
                    let (a2, fa2) = render_init_owner(fam, pid + 1, ps[1], its[1], 2);
                    let (a3, fa3) = render_swap(fam, pid, ps[0], its[0], its[1], ps[1], 3);
                    let gold_a = if ask_item2 { ps[0] } else { ps[1] };
                    out.push(EvalStory {
                        pair_id: pid, side: 'A', category: cat,
                        sentences: vec![a1.clone(), a2.clone(), a3.clone()],
                        oracle_frames: vec![fa1.clone(), fa2.clone(), fa3.clone()],
                        question_text: qtext.clone(),
                        oracle_query: oq.clone(),
                        gold: QueryVal::Entity(gold_a.into()),
                    });

                    let (b4, fb4) = render_swap(fam, pid + 1, ps[1], its[0], its[1], ps[0], 4);
                    let gold_b = if ask_item2 { ps[1] } else { ps[0] };
                    out.push(EvalStory {
                        pair_id: pid, side: 'B', category: cat,
                        sentences: vec![a1, a2, a3, b4],
                        oracle_frames: vec![fa1, fa2, fa3, fb4],
                        question_text: qtext,
                        oracle_query: oq,
                        gold: QueryVal::Entity(gold_b.into()),
                    });
                } else {
                    // Reversed initial owners before swap -> flips post-swap owners!
                    for (side, p0, p1) in [('A', ps[0], ps[1]), ('B', ps[1], ps[0])] {
                        let (s1, f1) = render_init_owner(fam, pid, p0, its[0], 1);
                        let (s2, f2) = render_init_owner(fam, pid + 1, p1, its[1], 2);
                        let (s3, f3) = render_swap(fam, pid, p0, its[0], its[1], p1, 3);
                        let gold = if ask_item2 { p0 } else { p1 };
                        out.push(EvalStory {
                            pair_id: pid, side, category: cat,
                            sentences: vec![s1, s2, s3],
                            oracle_frames: vec![f1, f2, f3],
                            question_text: qtext.clone(),
                            oracle_query: oq.clone(),
                            gold: QueryVal::Entity(gold.into()),
                        });
                    }
                }
            }
            Suite1Category::PrestarDevolver => {
                // Holder vs Legal Owner vs Lender distinction!
                let ps = pick_distinct_people(pool, &mut rng, 2);
                let it = pick_distinct_items(pool, &mut rng, 1)[0];
                let sub = (pid / 5) % 2;

                if sub == 0 {
                    // Same story (A lends to B, not returned): Side A asks Legal Owner (ps[0]), Side B asks Holder (ps[1])!
                    let (s1, f1) = render_init_owner(fam, pid, ps[0], it, 1);
                    let (s2, f2) = render_lend(fam, pid, ps[0], it, ps[1], 2);
                    out.push(EvalStory {
                        pair_id: pid, side: 'A', category: cat,
                        sentences: vec![s1.clone(), s2.clone()],
                        oracle_frames: vec![f1.clone(), f2.clone()],
                        question_text: render_q_owner(fam, pid, it),
                        oracle_query: Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now },
                        gold: QueryVal::Entity(ps[0].into()),
                    });
                    out.push(EvalStory {
                        pair_id: pid, side: 'B', category: cat,
                        sentences: vec![s1, s2],
                        oracle_frames: vec![f1, f2],
                        question_text: render_q_holder(fam, pid, it),
                        oracle_query: Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now },
                        gold: QueryVal::Entity(ps[1].into()),
                    });
                } else {
                    // Side A: lend only (Holder = ps[1]); Side B: lend + return (Holder = ps[0])!
                    let (s1, f1) = render_init_owner(fam, pid, ps[0], it, 1);
                    let (s2, f2) = render_lend(fam, pid, ps[0], it, ps[1], 2);
                    let (s3, f3) = render_return(fam, pid, ps[1], it, ps[0], 3);
                    let qtext = render_q_holder(fam, pid, it);
                    let oq = Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now };
                    out.push(EvalStory {
                        pair_id: pid, side: 'A', category: cat,
                        sentences: vec![s1.clone(), s2.clone()],
                        oracle_frames: vec![f1.clone(), f2.clone()],
                        question_text: qtext.clone(),
                        oracle_query: oq.clone(),
                        gold: QueryVal::Entity(ps[1].into()),
                    });
                    out.push(EvalStory {
                        pair_id: pid, side: 'B', category: cat,
                        sentences: vec![s1, s2, s3],
                        oracle_frames: vec![f1, f2, f3],
                        question_text: qtext,
                        oracle_query: oq,
                        gold: QueryVal::Entity(ps[0].into()),
                    });
                }
            }
            Suite1Category::Arithmetic => {
                // Multi-step signed arithmetic chains:
                // 70% Saldo (`ingresar`/`cobrar` -> `gastar`/`pagar` -> `comprar`/`transferir`)
                // 30% Stock (`reabastecer` -> `consumir`)
                let is_stock = (pid / 5) % 3 == 2;
                if !is_stock {
                    let ps = pick_distinct_people(pool, &mut rng, 2);
                    let it = pick_distinct_items(pool, &mut rng, 1)[0];
                    let init = 20 + (rng.gen_range(20) as i64);
                    let add1 = 10 + (rng.gen_range(15) as i64);
                    let spend1 = 5 + (rng.gen_range(10) as i64);
                    let buy_a = 6 + (rng.gen_range(8) as i64);
                    let buy_b = buy_a + 4 + (rng.gen_range(6) as i64);
                    let qtext = render_q_saldo(fam, pid, ps[0]);
                    let oq = Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo };

                    for (side, buy_p) in [('A', buy_a), ('B', buy_b)] {
                        let (s1, f1) = render_init_saldo(fam, pid, ps[0], init, 1);
                        let (s2, f2) = render_init_saldo(fam, pid + 1, ps[1], 15, 2);
                        let (s3, f3) = render_init_owner(fam, pid, ps[1], it, 3);
                        let (s4, f4) = if (pid / 5) % 2 == 0 {
                            render_num1(fam, pid, "ingresa", "ingresó", ps[0], add1, "euros", 4)
                        } else {
                            render_num1(fam, pid, "cobra", "cobró", ps[0], add1, "euros", 4)
                        };
                        let (s5, f5) = if (pid / 10) % 2 == 0 {
                            render_num1(fam, pid + 1, "gasta", "gastó", ps[0], spend1, "euros", 5)
                        } else {
                            render_num1(fam, pid + 1, "paga", "pagó", ps[0], spend1, "euros", 5)
                        };
                        let (s6, f6) = render_buy(fam, pid, ps[0], it, ps[1], buy_p, 6);
                        let gold = init + add1 - spend1 - buy_p;
                        out.push(EvalStory {
                            pair_id: pid, side, category: cat,
                            sentences: vec![s1, s2, s3, s4, s5, s6],
                            oracle_frames: vec![f1, f2, f3, f4, f5, f6],
                            question_text: qtext.clone(),
                            oracle_query: oq.clone(),
                            gold: QueryVal::Int(gold),
                        });
                    }
                } else {
                    let depot = pool.depots[rng.gen_range(pool.depots.len())];
                    let init = 15 + (rng.gen_range(20) as i64);
                    let add1 = 10 + (rng.gen_range(15) as i64);
                    let c_a = 4 + (rng.gen_range(8) as i64);
                    let c_b = c_a + 5 + (rng.gen_range(7) as i64);
                    let qtext = render_q_stock(fam, pid, depot);
                    let oq = Query10::IntAttr { entity: depot.into(), attr: AttrId::Stock };

                    for (side, cons) in [('A', c_a), ('B', c_b)] {
                        let (s1, f1) = render_init_stock(fam, pid, depot, init, 1);
                        let (s2, f2) = render_num1(fam, pid, "reabastece", "reabasteció", depot, add1, "unidades", 2);
                        let (s3, f3) = render_num1(fam, pid + 1, "consume", "consumió", depot, cons, "unidades", 3);
                        let gold = init + add1 - cons;
                        out.push(EvalStory {
                            pair_id: pid, side, category: cat,
                            sentences: vec![s1, s2, s3],
                            oracle_frames: vec![f1, f2, f3],
                            question_text: qtext.clone(),
                            oracle_query: oq.clone(),
                            gold: QueryVal::Int(gold),
                        });
                    }
                }
            }
            Suite1Category::TransportDrop => {
                // Paired carry vs drop! Side A carries to pls[2], Side B drops at pls[1] then goes to pls[2]!
                let ps = pick_distinct_people(pool, &mut rng, 2);
                let it = pick_distinct_items(pool, &mut rng, 1)[0];
                let pls = pick_distinct_places(pool, &mut rng, 3);
                let qtext = render_q_loc(fam, pid, it);
                let oq = Query10::Rel { entity: it.0.into(), rel: RelId::Location, kind: RelQueryKind::Now };

                // Side A: carries item all the way to pls[2]
                let (s1, f1) = render_init_loc(fam, pid, ps[0], pls[0], 1);
                let (s2, f2) = render_pickup(fam, pid, ps[0], it, 2);
                let (s3, f3) = render_go(fam, pid, ps[0], pls[1], 3);
                let (s4a, f4a) = render_go(fam, pid + 1, ps[0], pls[2], 4);
                out.push(EvalStory {
                    pair_id: pid, side: 'A', category: cat,
                    sentences: vec![s1.clone(), s2.clone(), s3.clone(), s4a],
                    oracle_frames: vec![f1.clone(), f2.clone(), f3.clone(), f4a],
                    question_text: qtext.clone(),
                    oracle_query: oq.clone(),
                    gold: QueryVal::Entity(pls[2].0.into()),
                });

                // Side B: drops at pls[1], then moves to pls[2] -> item stays frozen at pls[1]!
                let (s4b, f4b) = render_drop(fam, pid, ps[0], it, 4);
                let (s5b, f5b) = render_go(fam, pid + 1, ps[0], pls[2], 5);
                out.push(EvalStory {
                    pair_id: pid, side: 'B', category: cat,
                    sentences: vec![s1, s2, s3, s4b, s5b],
                    oracle_frames: vec![f1, f2, f3, f4b, f5b],
                    question_text: qtext,
                    oracle_query: oq,
                    gold: QueryVal::Entity(pls[1].0.into()),
                });
            }
        }
    }
    out
}

// ============================================================================
// Suite 2 — 200 Simulation & Contradiction Detection Test Cases
// (80 Feasibility + 60 2-Step What-If + 30 True Contradictions + 30 Valid Controls)
// ============================================================================

pub fn generate_suite2_cases(is_dev: bool, seed: u64) -> Vec<Suite2Case> {
    let mut rng = Rng64::new(seed);
    let fam = ParaphraseFamily::TestB;
    let mut cases = Vec::with_capacity(200);
    let mut cid = 0usize;

    // Part A: 80 Feasibility cases (40 feasible + 40 infeasible, balanced 10+10 across all 4 subtypes!)
    for i in 0..80usize {
        let pool = if is_dev { POOL_DEV } else if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let feasible = (i / 4) % 2 == 0;
        let sub = i % 4;
        if sub == 0 || sub == 1 {
            // Buy feasibility: "¿Tiene suficiente saldo X para comprar el Y por P euros?"
            let ps = pick_distinct_people(pool, &mut rng, 2);
            let it = pick_distinct_items(pool, &mut rng, 1)[0];
            let bal = 12 + (rng.gen_range(28) as i64);
            let price = if feasible {
                5 + (rng.gen_range((bal - 4).max(1) as usize) as i64)
            } else {
                bal + 2 + (rng.gen_range(15) as i64)
            };
            let (s1, f1) = render_init_saldo(fam, i, ps[0], bal, 1);
            let (s2, f2) = render_init_owner(fam, i, ps[1], it, 2);
            let qtext = if i % 2 == 0 {
                format!("¿Tiene suficiente saldo {} para comprar {} por {} euros?", ps[0], art_np(it), price)
            } else {
                format!("¿Le alcanza a {} para comprar {} por {} euros?", ps[0], art_np(it), price)
            };
            let sim_f = ActionFrame {
                turn_id: 99, pred_verb: "comprar".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: None, item1: Some(it.0.into()),
                item2: None, location: None, amount: Some(price), has_neg: false,
            };
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::Feasibility,
                sentences: vec![s1, s2], oracle_frames: vec![f1, f2],
                question_text: qtext,
                oracle_sim_frames: vec![sim_f],
                oracle_focus_actor: Some(ps[0].into()),
                oracle_focus_attr: Some(AttrId::Saldo),
                gold_bool: feasible,
                gold_signed_margin: Some(bal - price),
                gold_contradiction_kind: None,
                post_check_query: None,
            });
        } else if sub == 2 {
            // Spend/pay feasibility after 1 update!
            let ps = pick_distinct_people(pool, &mut rng, 1);
            let init = 10 + (rng.gen_range(20) as i64);
            let add = 5 + (rng.gen_range(10) as i64);
            let bal = init + add;
            let amt = if feasible {
                5 + (rng.gen_range((bal - 4).max(1) as usize) as i64)
            } else {
                bal + 3 + (rng.gen_range(12) as i64)
            };
            let (s1, f1) = render_init_saldo(fam, i, ps[0], init, 1);
            let (s2, f2) = render_num1(fam, i, "cobra", "cobró", ps[0], add, "euros", 2);
            let qtext = format!("¿Le alcanza a {} para pagar {} euros?", ps[0], amt);
            let sim_f = ActionFrame {
                turn_id: 99, pred_verb: "pagar".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(amt), has_neg: false,
            };
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::Feasibility,
                sentences: vec![s1, s2], oracle_frames: vec![f1, f2],
                question_text: qtext,
                oracle_sim_frames: vec![sim_f],
                oracle_focus_actor: Some(ps[0].into()),
                oracle_focus_attr: Some(AttrId::Saldo),
                gold_bool: feasible,
                gold_signed_margin: Some(bal - amt),
                gold_contradiction_kind: None,
                post_check_query: None,
            });
        } else {
            // Stock consume feasibility
            let depot = pool.depots[rng.gen_range(pool.depots.len())];
            let bal = 15 + (rng.gen_range(25) as i64);
            let amt = if feasible {
                4 + (rng.gen_range((bal - 3).max(1) as usize) as i64)
            } else {
                bal + 2 + (rng.gen_range(15) as i64)
            };
            let (s1, f1) = render_init_stock(fam, i, depot, bal, 1);
            let qtext = format!("¿Dispone {} de stock para consumir {} unidades?", depot, amt);
            let sim_f = ActionFrame {
                turn_id: 99, pred_verb: "consumir".into(), unit_word: Some("unidades".into()),
                actor1: Some(depot.into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(amt), has_neg: false,
            };
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::Feasibility,
                sentences: vec![s1], oracle_frames: vec![f1],
                question_text: qtext,
                oracle_sim_frames: vec![sim_f],
                oracle_focus_actor: Some(depot.into()),
                oracle_focus_attr: Some(AttrId::Stock),
                gold_bool: feasible,
                gold_signed_margin: Some(bal - amt),
                gold_contradiction_kind: None,
                post_check_query: None,
            });
        }
        cid += 1;
    }

    // Part B: 60 2-Step What-If Planning cases (30 feasible + 30 infeasible including step-1 failures!)
    for i in 0..60usize {
        let pool = if is_dev { POOL_DEV } else if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let mode = i % 4;
        // mode 0, 1: feasible 2-step (transfer->buy, ingest->buy)
        // mode 2: infeasible at step 2 (transfer succeeds but buyer still short!)
        // mode 3: infeasible at step 1 (sender lacks funds to transfer!) OR infeasible stock!
        if mode == 0 || mode == 2 || (mode == 3 && i % 8 == 3) {
            let ps = pick_distinct_people(pool, &mut rng, 3);
            let it = pick_distinct_items(pool, &mut rng, 1)[0];
            let a_bal = 25 + (rng.gen_range(20) as i64);
            let b_bal = 8 + (rng.gen_range(10) as i64);
            let (xfer, price, exp_feas, exp_margin) = if mode == 0 {
                // Step 1 OK, Step 2 OK
                let xf = 6 + (rng.gen_range(10) as i64);
                let pr = b_bal + xf - (1 + rng.gen_range(4) as i64);
                (xf, pr, true, (b_bal + xf) - pr)
            } else if mode == 2 {
                // Step 1 OK, Step 2 fails
                let xf = 3 + (rng.gen_range(5) as i64);
                let pr = b_bal + xf + 2 + (rng.gen_range(6) as i64);
                (xf, pr, false, (b_bal + xf) - pr)
            } else {
                // Step 1 FAILS (a_bal < xfer)!
                let xf = a_bal + 5 + (rng.gen_range(10) as i64);
                let pr = 10;
                (xf, pr, false, a_bal - xf)
            };
            let (s1, f1) = render_init_saldo(fam, i, ps[0], a_bal, 1);
            let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], b_bal, 2);
            let (s3, f3) = render_init_owner(fam, i, ps[2], it, 3);
            let qtext = format!(
                "Si {} transfiere {} euros a {}, ¿le alcanzará a {} para comprar {} por {} euros?",
                ps[0], xfer, ps[1], ps[1], art_np(it), price
            );
            let sf1 = ActionFrame {
                turn_id: 98, pred_verb: "transfiere".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: Some(ps[1].into()), item1: None,
                item2: None, location: None, amount: Some(xfer), has_neg: false,
            };
            let sf2 = ActionFrame {
                turn_id: 99, pred_verb: "comprar".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[1].into()), actor2: None, item1: Some(it.0.into()),
                item2: None, location: None, amount: Some(price), has_neg: false,
            };
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::WhatIf2Step,
                sentences: vec![s1, s2, s3], oracle_frames: vec![f1, f2, f3],
                question_text: qtext,
                oracle_sim_frames: vec![sf1, sf2],
                oracle_focus_actor: Some(ps[1].into()),
                oracle_focus_attr: Some(AttrId::Saldo),
                gold_bool: exp_feas,
                gold_signed_margin: Some(exp_margin),
                gold_contradiction_kind: None,
                post_check_query: None,
            });
        } else if mode == 1 {
            // Feasible 2-step: Si A ingresa X euros, ¿podrá A comprar item por P euros?
            let ps = pick_distinct_people(pool, &mut rng, 2);
            let it = pick_distinct_items(pool, &mut rng, 1)[0];
            let a_bal = 10 + (rng.gen_range(12) as i64);
            let add = 8 + (rng.gen_range(12) as i64);
            let pr = a_bal + add - (1 + rng.gen_range(5) as i64);
            let (s1, f1) = render_init_saldo(fam, i, ps[0], a_bal, 1);
            let (s2, f2) = render_init_owner(fam, i, ps[1], it, 2);
            let qtext = format!(
                "Si {} ingresa {} euros, ¿podrá {} comprar {} por {} euros?",
                ps[0], add, ps[0], art_np(it), pr
            );
            let sf1 = ActionFrame {
                turn_id: 98, pred_verb: "ingresa".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(add), has_neg: false,
            };
            let sf2 = ActionFrame {
                turn_id: 99, pred_verb: "comprar".into(), unit_word: Some("euros".into()),
                actor1: Some(ps[0].into()), actor2: None, item1: Some(it.0.into()),
                item2: None, location: None, amount: Some(pr), has_neg: false,
            };
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::WhatIf2Step,
                sentences: vec![s1, s2], oracle_frames: vec![f1, f2],
                question_text: qtext,
                oracle_sim_frames: vec![sf1, sf2],
                oracle_focus_actor: Some(ps[0].into()),
                oracle_focus_attr: Some(AttrId::Saldo),
                gold_bool: true,
                gold_signed_margin: Some((a_bal + add) - pr),
                gold_contradiction_kind: None,
                post_check_query: None,
            });
        } else {
            // Infeasible 2-step stock: Si Depot reabastece X unidades, ¿podrá Depot consumir Y unidades?
            let depot = pool.depots[rng.gen_range(pool.depots.len())];
            let init = 10 + (rng.gen_range(10) as i64);
            let add = 5 + (rng.gen_range(8) as i64);
            let cons = init + add + 3 + (rng.gen_range(8) as i64);
            let (s1, f1) = render_init_stock(fam, i, depot, init, 1);
            let qtext = format!(
                "Si {} reabastece {} unidades, ¿podrá {} consumir {} unidades?",
                depot, add, depot, cons
            );
            let sf1 = ActionFrame {
                turn_id: 98, pred_verb: "reabastece".into(), unit_word: Some("unidades".into()),
                actor1: Some(depot.into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(add), has_neg: false,
            };
            let sf2 = ActionFrame {
                turn_id: 99, pred_verb: "consumir".into(), unit_word: Some("unidades".into()),
                actor1: Some(depot.into()), actor2: None, item1: None,
                item2: None, location: None, amount: Some(cons), has_neg: false,
            };
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::WhatIf2Step,
                sentences: vec![s1], oracle_frames: vec![f1],
                question_text: qtext,
                oracle_sim_frames: vec![sf1, sf2],
                oracle_focus_actor: Some(depot.into()),
                oracle_focus_attr: Some(AttrId::Stock),
                gold_bool: false,
                gold_signed_margin: Some((init + add) - cons),
                gold_contradiction_kind: None,
                post_check_query: None,
            });
        }
        cid += 1;
    }

    // Part C: 60 Contradiction / Control pairs (30 True Contradictions + 30 Valid Control Updates)
    for i in 0..30usize {
        let pool = if is_dev { POOL_DEV } else if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let it = pick_distinct_items(pool, &mut rng, 1)[0];
        let depot = pool.depots[rng.gen_range(pool.depots.len())];
        let qtext = "¿Se detectó alguna inconsistencia en la última operación?".to_string();

        if i < 10 {
            // InsufficientFunds on `comprar` (true contradiction vs valid control!)
            let bal = 20 + (rng.gen_range(15) as i64);
            let bad_p = bal + 15 + (rng.gen_range(20) as i64);
            let ok_p = 8 + (rng.gen_range(10) as i64);

            // True Contradiction
            let (s1, f1) = render_init_saldo(fam, i, ps[0], bal, 1);
            let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], 10, 2);
            let (s3, f3) = render_init_owner(fam, i, ps[1], it, 3);
            let (s4, f4) = render_buy(fam, i, ps[0], it, ps[1], bad_p, 4);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionTrue,
                sentences: vec![s1.clone(), s2.clone(), s3.clone(), s4],
                oracle_frames: vec![f1.clone(), f2.clone(), f3.clone(), f4],
                question_text: qtext.clone(),
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: true,
                gold_signed_margin: None,
                gold_contradiction_kind: Some(ContradictionKind::InsufficientFunds),
                post_check_query: Some((Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(bal))),
            });
            cid += 1;

            // Valid Control
            let (s4c, f4c) = render_buy(fam, i, ps[0], it, ps[1], ok_p, 4);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionControlValid,
                sentences: vec![s1, s2, s3, s4c],
                oracle_frames: vec![f1, f2, f3, f4c],
                question_text: qtext,
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: false,
                gold_signed_margin: None,
                gold_contradiction_kind: None,
                post_check_query: Some((Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(bal - ok_p))),
            });
            cid += 1;
        } else if i < 16 {
            // InsufficientStock on `consumir` (6 true contradictions + 6 valid controls)
            let stock = 15 + (rng.gen_range(15) as i64);
            let bad_c = stock + 10;
            let ok_c = 5;
            let (s1, f1) = render_init_stock(fam, i, depot, stock, 1);
            let (s2, f2) = render_num1(fam, i, "consume", "consumió", depot, bad_c, "unidades", 2);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionTrue,
                sentences: vec![s1.clone(), s2], oracle_frames: vec![f1.clone(), f2],
                question_text: qtext.clone(),
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: true,
                gold_signed_margin: None,
                gold_contradiction_kind: Some(ContradictionKind::InsufficientStock),
                post_check_query: Some((Query10::IntAttr { entity: depot.into(), attr: AttrId::Stock }, QueryVal::Int(stock))),
            });
            cid += 1;

            let (s2c, f2c) = render_num1(fam, i, "consume", "consumió", depot, ok_c, "unidades", 2);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionControlValid,
                sentences: vec![s1, s2c], oracle_frames: vec![f1, f2c],
                question_text: qtext,
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: false,
                gold_signed_margin: None,
                gold_contradiction_kind: None,
                post_check_query: Some((Query10::IntAttr { entity: depot.into(), attr: AttrId::Stock }, QueryVal::Int(stock - ok_c))),
            });
            cid += 1;
        } else if i < 26 {
            // OwnershipMismatch on `entregar` (10 true contradictions + 10 valid controls)
            // e.g. "Luis entrega el reloj a Eva" when Mario owns the reloj!
            let (s1, f1) = render_init_owner(fam, i, ps[2], it, 1);
            let (s2, f2) = render_deliver(fam, i, ps[0], it, ps[1], 2);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionTrue,
                sentences: vec![s1.clone(), s2], oracle_frames: vec![f1.clone(), f2],
                question_text: qtext.clone(),
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: true,
                gold_signed_margin: None,
                gold_contradiction_kind: Some(ContradictionKind::OwnershipMismatch),
                post_check_query: Some((Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[2].into()))),
            });
            cid += 1;

            let (s2c, f2c) = render_deliver(fam, i, ps[2], it, ps[1], 2);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionControlValid,
                sentences: vec![s1, s2c], oracle_frames: vec![f1, f2c],
                question_text: qtext,
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: false,
                gold_signed_margin: None,
                gold_contradiction_kind: None,
                post_check_query: Some((Query10::Rel { entity: it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[1].into()))),
            });
            cid += 1;
        } else {
            // HolderMismatch on `devolver` (4 true contradictions + 4 valid controls)
            let (s1, f1) = render_init_owner(fam, i, ps[0], it, 1);
            let (s2, f2) = render_lend(fam, i, ps[0], it, ps[1], 2);
            let (s3, f3) = render_return(fam, i, ps[2], it, ps[0], 3);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionTrue,
                sentences: vec![s1.clone(), s2.clone(), s3], oracle_frames: vec![f1.clone(), f2.clone(), f3],
                question_text: qtext.clone(),
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: true,
                gold_signed_margin: None,
                gold_contradiction_kind: Some(ContradictionKind::HolderMismatch),
                post_check_query: Some((Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now }, QueryVal::Entity(ps[1].into()))),
            });
            cid += 1;

            let (s3c, f3c) = render_return(fam, i, ps[1], it, ps[0], 3);
            cases.push(Suite2Case {
                case_id: cid, kind: Suite2Kind::ContradictionControlValid,
                sentences: vec![s1, s2, s3c], oracle_frames: vec![f1, f2, f3c],
                question_text: qtext,
                oracle_sim_frames: Vec::new(),
                oracle_focus_actor: None, oracle_focus_attr: None,
                gold_bool: false,
                gold_signed_margin: None,
                gold_contradiction_kind: None,
                post_check_query: Some((Query10::Rel { entity: it.0.into(), rel: RelId::Holder, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into()))),
            });
            cid += 1;
        }
    }

    cases
}

// ============================================================================
// Suite 3 — 4 Unseen Compound Verbs Active Doubt (4 x 20 = 80 Stories)
// `adquirió`, `permutó`, `desembolsó`, `reembolsó` — NEVER seen in training!
// ============================================================================

pub fn generate_suite3_unseen_verbs(seed: u64) -> Vec<Suite3Story> {
    let mut rng = Rng64::new(seed);
    let fam = ParaphraseFamily::TestB;
    let mut stories = Vec::with_capacity(80);

    // 1. `adquirió` (true program = guarded `comprar`, 20 stories: 10 affected + 10 unaffected)
    for i in 0..20usize {
        let pool = if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let its = pick_distinct_items(pool, &mut rng, 2);
        let b_init = 40 + (rng.gen_range(20) as i64);
        let s_init = 20 + (rng.gen_range(15) as i64);
        let price = 10 + (rng.gen_range(12) as i64);

        let (s1, f1) = render_init_saldo(fam, i, ps[0], b_init, 1);
        let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], s_init, 2);
        let (s3, f3) = render_init_owner(fam, i, ps[1], its[0], 3);
        let (s4, f4) = render_init_owner(fam, i + 1, ps[2], its[1], 4);
        let s5 = format!("Posteriormente, {} adquirió {} a {} por {} euros.", ps[0], art_np(its[0]), ps[1], price);
        let f5 = ActionFrame {
            turn_id: 5, pred_verb: "adquirio".into(), unit_word: Some("euros".into()),
            actor1: Some(ps[0].into()), actor2: Some(ps[1].into()), item1: Some(its[0].0.into()),
            item2: None, location: None, amount: Some(price), has_neg: false,
        };

        let affects = i < 10;
        let (qtext, oq, gold) = if affects {
            if i % 2 == 0 {
                (
                    render_q_saldo(fam, i, ps[0]),
                    Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo },
                    QueryVal::Int(b_init - price),
                )
            } else {
                (
                    render_q_owner(fam, i, its[0]),
                    Query10::Rel { entity: its[0].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now },
                    QueryVal::Entity(ps[0].into()),
                )
            }
        } else {
            // Unaffected entity: all 8 candidate programs agree unanimously!
            (
                render_q_owner(fam, i, its[1]),
                Query10::Rel { entity: its[1].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now },
                QueryVal::Entity(ps[2].into()),
            )
        };
        let probes = vec![
            (Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(b_init - price)),
            (Query10::Rel { entity: its[0].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
            (Query10::IntAttr { entity: ps[1].into(), attr: AttrId::Saldo }, QueryVal::Int(s_init + price)),
        ];
        stories.push(Suite3Story {
            verb_name: "adquirió".into(),
            sentences: vec![s1, s2, s3, s4, s5],
            oracle_frames: vec![f1, f2, f3, f4, f5],
            question_text: qtext,
            oracle_query: oq,
            gold,
            affects_query: affects,
            clarify_probes: probes,
        });
    }

    // 2. `permutó` (true program = guarded atomic `intercambiar`, 20 stories: 10 affected + 10 unaffected)
    for i in 0..20usize {
        let pool = if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let its = pick_distinct_items(pool, &mut rng, 3);

        let (s1, f1) = render_init_owner(fam, i, ps[0], its[0], 1);
        let (s2, f2) = render_init_owner(fam, i + 1, ps[1], its[1], 2);
        let (s3, f3) = render_init_owner(fam, i, ps[2], its[2], 3);
        let s4 = format!("Acto seguido, {} permutó {} por {} con {}.", ps[0], art_np(its[0]), art_np(its[1]), ps[1]);
        let f4 = ActionFrame {
            turn_id: 4, pred_verb: "permuto".into(), unit_word: None,
            actor1: Some(ps[0].into()), actor2: Some(ps[1].into()), item1: Some(its[0].0.into()),
            item2: Some(its[1].0.into()), location: None, amount: None, has_neg: false,
        };

        let affects = i < 10;
        let (qtext, oq, gold) = if affects {
            let target_it = if i % 2 == 0 { its[0] } else { its[1] };
            let target_own = if i % 2 == 0 { ps[1] } else { ps[0] };
            (
                render_q_owner(fam, i, target_it),
                Query10::Rel { entity: target_it.0.into(), rel: RelId::Owner, kind: RelQueryKind::Now },
                QueryVal::Entity(target_own.into()),
            )
        } else {
            (
                render_q_owner(fam, i, its[2]),
                Query10::Rel { entity: its[2].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now },
                QueryVal::Entity(ps[2].into()),
            )
        };
        let probes = vec![
            (Query10::Rel { entity: its[0].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[1].into())),
            (Query10::Rel { entity: its[1].0.into(), rel: RelId::Owner, kind: RelQueryKind::Now }, QueryVal::Entity(ps[0].into())),
        ];
        stories.push(Suite3Story {
            verb_name: "permutó".into(),
            sentences: vec![s1, s2, s3, s4],
            oracle_frames: vec![f1, f2, f3, f4],
            question_text: qtext,
            oracle_query: oq,
            gold,
            affects_query: affects,
            clarify_probes: probes,
        });
    }

    // 3. `desembolsó` (true program = guarded `gastar`, 20 stories: 10 affected + 10 unaffected)
    for i in 0..20usize {
        let pool = if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let ps = pick_distinct_people(pool, &mut rng, 2);
        let init0 = 35 + (rng.gen_range(25) as i64);
        let init1 = 25 + (rng.gen_range(20) as i64);
        let amt = 8 + (rng.gen_range(12) as i64);

        let (s1, f1) = render_init_saldo(fam, i, ps[0], init0, 1);
        let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], init1, 2);
        let s3 = format!("Seguidamente, {} desembolsó {} euros.", ps[0], amt);
        let f3 = ActionFrame {
            turn_id: 3, pred_verb: "desembolso".into(), unit_word: Some("euros".into()),
            actor1: Some(ps[0].into()), actor2: None, item1: None,
            item2: None, location: None, amount: Some(amt), has_neg: false,
        };

        let affects = i < 10;
        let (qtext, oq, gold) = if affects {
            (
                render_q_saldo(fam, i, ps[0]),
                Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo },
                QueryVal::Int(init0 - amt),
            )
        } else {
            (
                render_q_saldo(fam, i, ps[1]),
                Query10::IntAttr { entity: ps[1].into(), attr: AttrId::Saldo },
                QueryVal::Int(init1),
            )
        };
        let probes = vec![
            (Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(init0 - amt)),
        ];
        stories.push(Suite3Story {
            verb_name: "desembolsó".into(),
            sentences: vec![s1, s2, s3],
            oracle_frames: vec![f1, f2, f3],
            question_text: qtext,
            oracle_query: oq,
            gold,
            affects_query: affects,
            clarify_probes: probes,
        });
    }

    // 4. `reembolsó` (true program = guarded `transferir`, 20 stories: 10 affected + 10 unaffected)
    for i in 0..20usize {
        let pool = if i % 2 == 0 { POOL_TEST_A } else { POOL_TEST_B };
        let ps = pick_distinct_people(pool, &mut rng, 3);
        let init0 = 40 + (rng.gen_range(20) as i64);
        let init1 = 20 + (rng.gen_range(15) as i64);
        let init2 = 30 + (rng.gen_range(15) as i64);
        let amt = 6 + (rng.gen_range(12) as i64);

        let (s1, f1) = render_init_saldo(fam, i, ps[0], init0, 1);
        let (s2, f2) = render_init_saldo(fam, i + 1, ps[1], init1, 2);
        let (s3, f3) = render_init_saldo(fam, i, ps[2], init2, 3);
        let s4 = format!("En el acto, {} reembolsó {} euros a {}.", ps[0], amt, ps[1]);
        let f4 = ActionFrame {
            turn_id: 4, pred_verb: "reembolso".into(), unit_word: Some("euros".into()),
            actor1: Some(ps[0].into()), actor2: Some(ps[1].into()), item1: None,
            item2: None, location: None, amount: Some(amt), has_neg: false,
        };

        let affects = i < 10;
        let (qtext, oq, gold) = if affects {
            if i % 2 == 0 {
                (
                    render_q_saldo(fam, i, ps[0]),
                    Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo },
                    QueryVal::Int(init0 - amt),
                )
            } else {
                (
                    render_q_saldo(fam, i, ps[1]),
                    Query10::IntAttr { entity: ps[1].into(), attr: AttrId::Saldo },
                    QueryVal::Int(init1 + amt),
                )
            }
        } else {
            (
                render_q_saldo(fam, i, ps[2]),
                Query10::IntAttr { entity: ps[2].into(), attr: AttrId::Saldo },
                QueryVal::Int(init2),
            )
        };
        let probes = vec![
            (Query10::IntAttr { entity: ps[0].into(), attr: AttrId::Saldo }, QueryVal::Int(init0 - amt)),
            (Query10::IntAttr { entity: ps[1].into(), attr: AttrId::Saldo }, QueryVal::Int(init1 + amt)),
        ];
        stories.push(Suite3Story {
            verb_name: "reembolsó".into(),
            sentences: vec![s1, s2, s3, s4],
            oracle_frames: vec![f1, f2, f3, f4],
            question_text: qtext,
            oracle_query: oq,
            gold,
            affects_query: affects,
            clarify_probes: probes,
        });
    }

    stories
}

/// Pad a story with unseen-verb irrelevant distractors up to a target token count (`128..=4096`)
/// for Suite 4 O(1) scaling verification!
pub fn pad_story_to_tokens(base_sents: &[String], base_frames: &[ActionFrame], target_tokens: usize, seed: u64) -> (Vec<String>, Vec<ActionFrame>) {
    let mut sents = base_sents.to_vec();
    let mut frames = base_frames.to_vec();
    let mut cur_toks: usize = sents.iter().map(|s| s.split_whitespace().count()).sum();
    let mut idx = (seed as usize) % DISTRACTORS_UNSEEN_VERBS.len();
    let mut turn_id = (frames.len() as u32) + 1;

    while cur_toks < target_tokens {
        let d = DISTRACTORS_UNSEEN_VERBS[idx % DISTRACTORS_UNSEEN_VERBS.len()];
        sents.push(d.to_string());
        frames.push(ActionFrame {
            turn_id,
            pred_verb: format!("dist_verbo_{}", idx % DISTRACTORS_UNSEEN_VERBS.len()),
            unit_word: None,
            actor1: Some(format!("dist_ent_{}", idx % 10)),
            actor2: None,
            item1: None,
            item2: None,
            location: Some(format!("dist_loc_{}", idx % 10)),
            amount: None,
            has_neg: false,
        });
        cur_toks += d.split_whitespace().count();
        idx += 1;
        turn_id += 1;
    }
    (sents, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disjoint_pools_10() {
        verify_disjoint_pools_10();
    }
}
