//! Pure-integer (`0 FLOPs`) Spanish UTF-8 normalization, light morphological stemming,
//! stopword filtering, sentence span extraction, and integer log2 bucketing.
use crate::hash_sha::{hash_bigram64, hash_str64};

/// Pure-integer floor(log2(n)) bucket (0 FLOPs!).
#[inline(always)]
pub fn int_log2_bucket(n: u32) -> u32 {
    if n == 0 {
        0
    } else {
        31 - n.leading_zeros()
    }
}

/// Fold Spanish diacritics and lowercase to clean ASCII key while keeping digits.
pub fn fold_es_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let mapped = match ch {
            'Á' | 'À' | 'Â' | 'Ä' | 'á' | 'à' | 'â' | 'ä' => 'a',
            'É' | 'È' | 'Ê' | 'Ë' | 'é' | 'è' | 'ê' | 'ë' => 'e',
            'Í' | 'Ì' | 'Î' | 'Ï' | 'í' | 'ì' | 'î' | 'ï' => 'i',
            'Ó' | 'Ò' | 'Ô' | 'Ö' | 'ó' | 'ò' | 'ô' | 'ö' => 'o',
            'Ú' | 'Ù' | 'Û' | 'Ü' | 'ú' | 'ù' | 'û' | 'ü' => 'u',
            'Ñ' | 'ñ' => 'n',
            'A'..='Z' => (ch as u8 + 32) as char,
            'a'..='z' | '0'..='9' => ch,
            _ => ' ',
        };
        out.push(mapped);
    }
    out
}

/// Light deterministic Spanish morphological stemmer (strictly pure integer/byte ops, 0 FLOPs).
/// Preserves short acronyms (adn, arn, atp, ram, cpu, sql, pib, api, dns, pas, luz, sol) intact!
pub fn stem_es(word: &str) -> String {
    let b = word.as_bytes();
    if b.len() <= 4 || b.iter().all(|c| c.is_ascii_digit()) {
        return word.to_string();
    }
    // High-frequency Spanish derivational & inflectional suffixes (longest first)
    const SUFFIXES: &[(&str, usize)] = &[
        ("amientos", 4),
        ("imientos", 4),
        ("aciones", 4),
        ("iciones", 4),
        ("amiento", 4),
        ("imiento", 4),
        ("idades", 4),
        ("adoras", 4),
        ("adores", 4),
        ("ancias", 4),
        ("encias", 4),
        ("mente", 4),
        ("acion", 4),
        ("icion", 4),
        ("ciones", 4),
        ("siones", 4),
        ("idades", 4),
        ("idad", 4),
        ("cion", 4),
        ("sion", 4),
        ("ismo", 4),
        ("ista", 4),
        ("icos", 4),
        ("icas", 4),
        ("ivos", 4),
        ("ivas", 4),
        ("ando", 4),
        ("iendo", 4),
        ("aron", 4),
        ("ieron", 4),
        ("ados", 4),
        ("adas", 4),
        ("idos", 4),
        ("idas", 4),
        ("able", 4),
        ("ible", 4),
        ("ico", 4),
        ("ica", 4),
        ("ivo", 4),
        ("iva", 4),
        ("ado", 4),
        ("ada", 4),
        ("ido", 4),
        ("ida", 4),
        ("es", 4),
        ("os", 4),
        ("as", 4),
        ("s", 4),
    ];
    for &(suf, min_stem) in SUFFIXES {
        if word.len() >= suf.len() + min_stem && word.ends_with(suf) {
            return word[..word.len() - suf.len()].to_string();
        }
    }
    // Strip trailing gender vowel only on longer words (>= 6 chars) to merge e.g. biologico/biologica
    if word.len() >= 6 && (word.ends_with('a') || word.ends_with('o') || word.ends_with('e')) {
        return word[..word.len() - 1].to_string();
    }
    word.to_string()
}

/// Spanish functional & question-framing stopwords excluded from retrieval term scoring.
/// Note: Intent classification inspects raw folded words BEFORE stopword removal!
pub fn is_stopword_es(w: &str) -> bool {
    matches!(
        w,
        "a" | "al" | "algo" | "algun" | "alguna" | "algunas" | "algunos" | "ante" | "antes"
            | "aqui" | "asi" | "aun" | "aunque" | "bajo" | "bien" | "cada" | "casi" | "como"
            | "con" | "contra" | "cual" | "cuales" | "cuando" | "cuanto" | "cuantos" | "cuantas"
            | "de" | "del" | "desde" | "donde" | "durante" | "e" | "el" | "ella" | "ellas"
            | "ello" | "ellos" | "en" | "entre" | "era" | "eran" | "eres" | "es" | "esa"
            | "esas" | "ese" | "eso" | "esos" | "esta" | "estaba" | "estado" | "estan" | "estar"
            | "estas" | "este" | "esto" | "estos" | "fue" | "fueron" | "ha" | "habia" | "hace"
            | "hacen" | "hacer" | "hacia" | "han" | "hasta" | "hay" | "la" | "las" | "le"
            | "les" | "lo" | "los" | "mas" | "me" | "mi" | "mis" | "mucho" | "muchos" | "muy"
            | "ni" | "no" | "nos" | "nuestro" | "nuestra" | "o" | "otra" | "otras" | "otro"
            | "otros" | "para" | "pero" | "poco" | "poder" | "por" | "porque" | "puede"
            | "pueden" | "que" | "quien" | "quienes" | "se" | "sea" | "segun" | "ser" | "si"
            | "sido" | "siempre" | "sin" | "sino" | "sobre" | "solo" | "somos" | "son" | "soy"
            | "su" | "sus" | "tambien" | "tan" | "te" | "tener" | "tiene" | "tienen" | "toda"
            | "todas" | "todo" | "todos" | "tras" | "tu" | "tus" | "u" | "un" | "una" | "unas"
            | "uno" | "unos" | "ya" | "yo"
            // Common prompt/discourse wrapper words (non-entity framing)
            | "explica" | "explicar" | "explicame" | "forma" | "sencilla" | "sencillo"
            | "simple" | "resume" | "resumen" | "frase" | "breve" | "dame" | "dime"
            | "consejos" | "consejo" | "practicos" | "practico" | "practicas" | "practica"
            | "recomendaciones" | "pasos" | "mejores" | "mejorar" | "buena" | "buen"
            | "analogia" | "metafora" | "diferencia" | "diferencias" | "diferencian"
            | "compara" | "comparar" | "contraste" | "distingue" | "consiste" | "significa"
            | "funcion" | "funciones" | "papel" | "sirve" | "sirven" | "ayudan" | "ocurre"
            | "produce" | "producen" | "aparece" | "aparecen" | "deben" | "debe"
            | "establecen" | "afirma" | "provoco" | "tuvo" | "caracterizo" | "defendia"
            | "influye" | "mide" | "basa" | "aprovecha" | "hacerse"
            | "importantes" | "importante" | "importancia" | "principales" | "principal"
            | "actual" | "actuales" | "exacta" | "exacto" | "realiza" | "cumple" | "actua"
            | "actuan" | "desempena" | "almacena" | "protege" | "combate" | "preocupa"
            | "habita" | "divide" | "afecta" | "concepto" | "fenomeno" | "teoria"
            | "modelo" | "preparar" | "construir" | "manera" | "facil" | "clara"
            | "decisiva" | "tres" | "dos" | "cuatro" | "cinco"
    )
}

#[derive(Clone, Debug)]
pub struct TokenInfo {
    pub raw_folded: String,
    pub stem: String,
    pub hash: u64,
    pub is_stop: bool,
    pub is_number: bool,
    pub is_capitalized_mid: bool,
}

/// Tokenize Spanish text preserving raw folded form, stem, 64-bit hash, and mid-sentence capitalization.
pub fn tokenize_es(text: &str) -> Vec<TokenInfo> {
    let mut out = Vec::new();
    let mut cur_raw = String::new();
    let mut first_char_upper = false;
    let mut token_idx = 0usize;

    let flush = |raw: &mut String, upper: bool, idx: &mut usize, out: &mut Vec<TokenInfo>| {
        if raw.is_empty() {
            return;
        }
        let folded = fold_es_ascii(raw).trim().to_string();
        raw.clear();
        if folded.is_empty() || folded.len() < 2 {
            // Allow single digits? No, skip 1-char noise
            *idx += 1;
            return;
        }
        let is_num = folded.bytes().all(|b| b.is_ascii_digit());
        let is_stop = !is_num && is_stopword_es(&folded);
        let stem = stem_es(&folded);
        let hash = hash_str64(&stem);
        out.push(TokenInfo {
            raw_folded: folded,
            stem,
            hash,
            is_stop,
            is_number: is_num,
            is_capitalized_mid: upper && *idx > 0,
        });
        *idx += 1;
    };

    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '-' {
            if cur_raw.is_empty() {
                first_char_upper = ch.is_uppercase();
            }
            cur_raw.push(ch);
        } else {
            flush(&mut cur_raw, first_char_upper, &mut token_idx, &mut out);
            first_char_upper = false;
        }
    }
    flush(&mut cur_raw, first_char_upper, &mut token_idx, &mut out);
    out
}

/// Extract content stems (non-stopwords) and adjacent content bigrams.
pub fn extract_content_stems_and_bigrams(text: &str) -> (Vec<TokenInfo>, Vec<u64>) {
    let all = tokenize_es(text);
    let content: Vec<TokenInfo> = all.into_iter().filter(|t| !t.is_stop).collect();
    let mut bigrams = Vec::new();
    for win in content.windows(2) {
        bigrams.push(hash_bigram64(win[0].hash, win[1].hash));
    }
    (content, bigrams)
}

#[derive(Clone, Debug)]
pub struct SentenceSpan {
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Split Spanish prose into verbatim sentence spans `(byte_start, byte_end)` so that
/// `&text[span.byte_start..span.byte_end]` is ALWAYS a valid UTF-8 verbatim slice of `text`.
pub fn split_sentence_spans(text: &str) -> Vec<SentenceSpan> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut spans = Vec::new();
    let mut start = 0usize;

    // Trim leading spaces
    while start < len && bytes[start].is_ascii_whitespace() {
        start += 1;
    }

    let mut i = start;
    while i < len {
        let b = bytes[i];
        let is_end_punct = b == b'.' || b == b'!' || b == b'?';
        if is_end_punct {
            let mut end = i + 1;
            // Include closing quote/paren if immediately attached
            while end < len && matches!(bytes[end], b')' | b'"' | b'\'' | b']') {
                end += 1;
            }
            // Check if followed by whitespace + uppercase/Spanish start (or end of string)
            let at_end = end >= len;
            let next_starts_sent = if end + 1 < len && bytes[end].is_ascii_whitespace() {
                let mut j = end;
                while j < len && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < len {
                    // Avoid splitting common short abbreviations like "p. ej.", "Dr.", "etc."
                    let seg_len = end.saturating_sub(start);
                    let prev_tok_short = i >= 2
                        && bytes[i - 1].is_ascii_alphabetic()
                        && (i < 3 || !bytes[i - 2].is_ascii_alphabetic() || !bytes[i - 3].is_ascii_alphabetic());
                    if seg_len < 28 && prev_tok_short {
                        false
                    } else {
                        let ch = text[j..].chars().next().unwrap_or(' ');
                        ch.is_uppercase() || ch.is_ascii_digit() || ch == '¿' || ch == '¡' || ch == '«'
                    }
                } else {
                    true
                }
            } else {
                false
            };

            if at_end || next_starts_sent {
                let mut s_end = end;
                while s_end > start && bytes[s_end - 1].is_ascii_whitespace() {
                    s_end -= 1;
                }
                if s_end > start && (s_end - start) >= 18 {
                    spans.push(SentenceSpan {
                        byte_start: start,
                        byte_end: s_end,
                    });
                }
                start = end;
                while start < len && bytes[start].is_ascii_whitespace() {
                    start += 1;
                }
                i = start;
                continue;
            }
        }
        i += 1;
    }

    if start < len {
        let mut s_end = len;
        while s_end > start && bytes[s_end - 1].is_ascii_whitespace() {
            s_end -= 1;
        }
        if s_end > start && (s_end - start) >= 18 {
            spans.push(SentenceSpan {
                byte_start: start,
                byte_end: s_end,
            });
        }
    }
    if spans.is_empty() && !text.trim().is_empty() {
        let s = text.len() - text.trim_start().len();
        let e = text.trim_end().len();
        if e > s {
            spans.push(SentenceSpan {
                byte_start: s,
                byte_end: e,
            });
        }
    }
    spans
}
