//! Module 3 — ALANA 0.9a General OOV Epistemic Frame Gate (`0 FLOPs`, O(1), ZERO test leakage).
//!
//! Strictly learns its initial lexicon of known Spanish framing prefixes ONLY from
//! `datos_v07/es_train.tsv` (NEVER hardcoding test/dev phrases such as "Según rumores" or
//! "Aclaración retroactiva"!).
//!
//! When an incoming sentence carries an Out-Of-Vocabulary (OOV) framing prefix (before `:` or `,`,
//! or an unpunctuated complementizer `<1..3 words> que <Main Clause>`) WITHOUT an explicit
//! known training-set main-clause epistemic cue:
//!   - NEVER silently assume `Confirmed`!
//!   - Emit `ExtractedStep09::OovFrame` carrying a 3-Way Epistemic Frame Committee
//!     (`Confirmed` vs. `ModalRumor` vs. `RetroCorrection`) gated by Entity/Relation-Relevance
//!     inside `CommitteeState09` (`MAX_HYPOTHESES = 8`).
//!   - Upon receiving 1 clarification answer (`learn_frame_rule`), cache `<frame> -> EpistemicMode`
//!     permanently so every subsequent sentence resolves deterministically at `0 FLOPs` in O(1)!

use crate::extractor09::{
    assemble_frame_with_cues, frame_entity_value, frame_to_base_action_event, frame_to_event,
    is_closed_class_es, tokenize_spanish, AnnotatedSentence, ParsedFrame, QuestionParser09,
    RoleTagger09, Token, ROLE_CORR, ROLE_MOD,
};
use crate::hash_sha::FastMap;
use crate::state09::{EpistemicMode, Event, Modality, Polarity, RelType, WorldOp};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramingPrefix {
    pub key: String,
    pub raw: String,
}

/// Extract the introductory framing prefix of any Spanish sentence strictly from syntactic
/// tokenization (`in_intro == 1`, excluding trailing `:` / `,`), zero hardcoded lexemes!
pub fn extract_framing_prefix(toks: &[Token]) -> Option<FramingPrefix> {
    let mut norm_parts = Vec::new();
    let mut raw_parts = Vec::new();
    for t in toks {
        if t.in_intro == 1 && t.shape != 0 && !t.norm.is_empty() {
            norm_parts.push(t.norm.as_str());
            raw_parts.push(t.raw.as_str());
        }
    }
    if norm_parts.is_empty() {
        None
    } else {
        Some(FramingPrefix {
            key: norm_parts.join(" "),
            raw: raw_parts.join(" "),
        })
    }
}

/// Strictly data-driven Epistemic Frame Lexicon (O(1) hash lookup, `0 FLOPs`).
/// - `train_frames`: learned exclusively from `datos_v07/es_train.tsv` annotated sentences.
/// - `learned_frames`: cached online via 1-turn user/oracle clarification (`learn_frame_rule`).
#[derive(Clone, Debug, Default)]
pub struct FrameLexicon {
    pub train_frames: FastMap<String, EpistemicMode>,
    pub learned_frames: FastMap<String, EpistemicMode>,
}

impl FrameLexicon {
    /// Induce the known framing prefix lexicon strictly from `es_train` sentences & gold roles.
    pub fn from_train_sentences(samples: &[AnnotatedSentence]) -> Self {
        let mut votes: FastMap<String, [u32; 3]> = FastMap::default();
        for s in samples {
            let toks = tokenize_spanish(&s.text);
            if let Some(pref) = extract_framing_prefix(&toks) {
                let has_corr = s.gold_roles.contains(&ROLE_CORR);
                let has_mod = s.gold_roles.contains(&ROLE_MOD);
                let idx = if has_corr {
                    2
                } else if has_mod {
                    1
                } else {
                    0
                };
                votes.entry(pref.key).or_insert([0; 3])[idx] += 1;
            }
        }
        let mut train_frames = FastMap::default();
        for (k, counts) in votes {
            let mode = if counts[2] >= counts[1] && counts[2] >= counts[0] && counts[2] > 0 {
                EpistemicMode::RetroCorrection
            } else if counts[1] >= counts[0] && counts[1] > 0 {
                EpistemicMode::ModalRumor
            } else {
                EpistemicMode::Confirmed
            };
            train_frames.insert(k, mode);
        }
        Self {
            train_frames,
            learned_frames: FastMap::default(),
        }
    }

    #[inline]
    pub fn lookup(&self, frame_key: &str) -> Option<EpistemicMode> {
        if let Some(&m) = self.train_frames.get(frame_key) {
            return Some(m);
        }
        self.learned_frames.get(frame_key).copied()
    }

    #[inline]
    pub fn learn_frame_rule(&mut self, frame_key: &str, mode: EpistemicMode) {
        self.learned_frames.insert(frame_key.to_string(), mode);
    }

    pub fn clear_learned(&mut self) {
        self.learned_frames.clear();
    }

    pub fn train_frame_keys_sorted(&self) -> Vec<(String, &'static str)> {
        let mut out: Vec<(String, &'static str)> = self
            .train_frames
            .iter()
            .map(|(k, m)| (k.clone(), m.as_str()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }
}

/// Extract `(entity, value, rel_type)` consistent with a base action event for ModalRumor / RetroCorrection.
fn modal_retro_target(base_ev: &Event, frame: &ParsedFrame) -> (String, String, RelType) {
    match base_ev.op {
        WorldOp::Transfer => {
            if let Some(ref recip) = base_ev.arg3 {
                (base_ev.arg2.clone(), recip.clone(), RelType::Owner)
            } else {
                (base_ev.arg1.clone(), base_ev.arg2.clone(), RelType::Owner)
            }
        }
        WorldOp::MoveFollow => (base_ev.arg1.clone(), base_ev.arg2.clone(), RelType::Location),
        WorldOp::PickUp | WorldOp::DropFreeze => {
            (base_ev.arg2.clone(), base_ev.arg1.clone(), RelType::Owner)
        }
        WorldOp::SetFact | WorldOp::RetroCorrect | WorldOp::NegateRevoke | WorldOp::TentativeModal => {
            (base_ev.arg1.clone(), base_ev.arg2.clone(), base_ev.rel_type)
        }
        WorldOp::Skip => frame_entity_value(frame),
    }
}

/// Build the exact deterministic Event for a resolved `EpistemicMode`.
pub fn event_for_epistemic_mode(
    frame: &ParsedFrame,
    base_op: WorldOp,
    mode: EpistemicMode,
    turn_id: u32,
    source_id: u32,
) -> Event {
    let base_ev = if base_op == WorldOp::Skip {
        let (e1, e2, rel) = frame_entity_value(frame);
        if !e1.is_empty() && !e2.is_empty() {
            Event::simple(turn_id, source_id, WorldOp::SetFact, e1, e2, rel)
        } else {
            Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint)
        }
    } else {
        frame_to_base_action_event(frame, base_op, turn_id, source_id)
    };

    match mode {
        EpistemicMode::Confirmed => {
            if frame.has_known_main_neg {
                let (e1, e2, rel) = modal_retro_target(&base_ev, frame);
                Event {
                    turn_id,
                    source_id,
                    op: WorldOp::NegateRevoke,
                    arg1: e1,
                    arg2: e2,
                    arg3: None,
                    rel_type: rel,
                    polarity: Polarity::Negative,
                    modality: Modality::Certain,
                    retro_first: false,
                }
            } else if frame.has_known_main_mod {
                let (e1, e2, rel) = modal_retro_target(&base_ev, frame);
                Event {
                    turn_id,
                    source_id,
                    op: WorldOp::TentativeModal,
                    arg1: e1,
                    arg2: e2,
                    arg3: None,
                    rel_type: rel,
                    polarity: Polarity::Positive,
                    modality: Modality::Tentative,
                    retro_first: false,
                }
            } else if frame.has_known_main_corr {
                let (e1, e2, rel) = modal_retro_target(&base_ev, frame);
                Event {
                    turn_id,
                    source_id,
                    op: WorldOp::RetroCorrect,
                    arg1: e1,
                    arg2: e2,
                    arg3: None,
                    rel_type: rel,
                    polarity: Polarity::Positive,
                    modality: Modality::Certain,
                    retro_first: frame.has_first_time_cue,
                }
            } else {
                base_ev
            }
        }
        EpistemicMode::ModalRumor => {
            let (e1, e2, rel) = modal_retro_target(&base_ev, frame);
            Event {
                turn_id,
                source_id,
                op: WorldOp::TentativeModal,
                arg1: e1,
                arg2: e2,
                arg3: None,
                rel_type: rel,
                polarity: Polarity::Positive,
                modality: Modality::Tentative,
                retro_first: false,
            }
        }
        EpistemicMode::RetroCorrection => {
            let (e1, e2, rel) = modal_retro_target(&base_ev, frame);
            Event {
                turn_id,
                source_id,
                op: WorldOp::RetroCorrect,
                arg1: e1,
                arg2: e2,
                arg3: None,
                rel_type: rel,
                polarity: Polarity::Positive,
                modality: Modality::Certain,
                retro_first: frame.has_first_time_cue,
            }
        }
    }
}

/// Build the 3-Way Epistemic Frame Committee candidate events:
///   `[Confirmed, ModalRumor, RetroCorrection]`
pub fn build_tri_frame_events(
    frame: &ParsedFrame,
    base_op: WorldOp,
    turn_id: u32,
    source_id: u32,
) -> [(EpistemicMode, Event); 3] {
    [
        (
            EpistemicMode::Confirmed,
            event_for_epistemic_mode(frame, base_op, EpistemicMode::Confirmed, turn_id, source_id),
        ),
        (
            EpistemicMode::ModalRumor,
            event_for_epistemic_mode(frame, base_op, EpistemicMode::ModalRumor, turn_id, source_id),
        ),
        (
            EpistemicMode::RetroCorrection,
            event_for_epistemic_mode(frame, base_op, EpistemicMode::RetroCorrection, turn_id, source_id),
        ),
    ]
}

#[derive(Clone, Debug)]
pub enum ExtractedStep09 {
    Known(Event),
    Ambiguous {
        candidates: Vec<Event>,
        tag: String,
    },
    UnseenPredicate {
        pred_sig: String,
        candidate_events: Vec<(WorldOp, Event)>,
        sentence_arg_norms: Vec<String>,
    },
    OovFrame {
        frame_key: String,
        raw_frame: String,
        tri_events: [(EpistemicMode, Event); 3],
        sentence_arg_norms: Vec<String>,
    },
}

pub struct Alana09Pipeline {
    pub role_tagger: RoleTagger09,
    pub question_parser: QuestionParser09,
    pub pred_ops: FastMap<String, WorldOp>,
    pub verb_fallback_ops: FastMap<String, WorldOp>,
    pub frame_lexicon: FrameLexicon,
    pub low_margin_threshold: u64,
}

impl Alana09Pipeline {
    pub fn lookup_op(&self, frame: &ParsedFrame) -> Option<WorldOp> {
        if let Some(&op) = self.pred_ops.get(&frame.pred_sig) {
            return Some(op);
        }
        if let Some(&op) = self.verb_fallback_ops.get(&frame.core_verb) {
            return Some(op);
        }
        None
    }

    /// ALANA 0.8 baseline extraction (without Epistemic Frame Gate) for exact paired comparison.
    pub fn extract_sentence_v08_baseline(
        &self,
        sent: &str,
        turn_id: u32,
        source_id: u32,
    ) -> ExtractedStep09 {
        let toks = tokenize_spanish(sent);
        let tags = self.role_tagger.tag_tokens(&toks);
        let roles: Vec<u8> = tags.iter().map(|t| t.best_role).collect();
        let frame = assemble_frame_with_cues(
            &toks,
            &roles,
            &tags,
            Some(&self.role_tagger.known_main_neg),
            Some(&self.role_tagger.known_main_mod),
            Some(&self.role_tagger.known_main_corr),
        );

        if frame.has_neg || frame.has_mod || frame.has_corr {
            let ev = frame_to_event(&frame, WorldOp::SetFact, turn_id, source_id);
            return ExtractedStep09::Known(ev);
        }
        if frame.core_verb == "<no_pred>" {
            return ExtractedStep09::Known(Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint));
        }
        if let Some(op) = self.lookup_op(&frame) {
            let ev = frame_to_event(&frame, op, turn_id, source_id);
            ExtractedStep09::Known(ev)
        } else {
            let sentence_arg_norms = Self::collect_arg_norms(&toks, &frame.core_verb);
            let candidate_events = Self::build_unseen_pred_candidates(&frame, turn_id, source_id);
            ExtractedStep09::UnseenPredicate {
                pred_sig: frame.core_verb.clone(),
                candidate_events,
                sentence_arg_norms,
            }
        }
    }

    /// ALANA 0.9a General OOV Epistemic Frame Gate extraction (`0 FLOPs`, O(1)).
    pub fn extract_sentence_frame_gated(
        &self,
        sent: &str,
        turn_id: u32,
        source_id: u32,
        active_lexicon: &FrameLexicon,
    ) -> ExtractedStep09 {
        let toks = tokenize_spanish(sent);
        let tags = self.role_tagger.tag_tokens(&toks);
        let roles: Vec<u8> = tags.iter().map(|t| t.best_role).collect();
        let frame = assemble_frame_with_cues(
            &toks,
            &roles,
            &tags,
            Some(&self.role_tagger.known_main_neg),
            Some(&self.role_tagger.known_main_mod),
            Some(&self.role_tagger.known_main_corr),
        );

        // 1. Check if sentence carries a syntactic framing prefix (`:` / `,` / `... que`)
        if let Some(pref) = extract_framing_prefix(&toks) {
            if let Some(known_mode) = active_lexicon.lookup(&pref.key) {
                // Known training prefix OR cached 1-turn learned frame rule -> O(1) deterministic!
                if known_mode == EpistemicMode::Confirmed {
                    if frame.has_known_main_neg || frame.has_known_main_mod || frame.has_known_main_corr {
                        let ev = event_for_epistemic_mode(&frame, WorldOp::SetFact, EpistemicMode::Confirmed, turn_id, source_id);
                        return ExtractedStep09::Known(ev);
                    }
                    if frame.core_verb == "<no_pred>" {
                        return ExtractedStep09::Known(Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint));
                    }
                    if let Some(op) = self.lookup_op(&frame) {
                        return ExtractedStep09::Known(frame_to_base_action_event(&frame, op, turn_id, source_id));
                    } else {
                        let sentence_arg_norms = Self::collect_arg_norms(&toks, &frame.core_verb);
                        let candidate_events = Self::build_unseen_pred_candidates(&frame, turn_id, source_id);
                        return ExtractedStep09::UnseenPredicate {
                            pred_sig: frame.core_verb.clone(),
                            candidate_events,
                            sentence_arg_norms,
                        };
                    }
                } else {
                    // Deterministic ModalRumor or RetroCorrection from known/learned frame lexicon!
                    let base_op = self.lookup_op(&frame).unwrap_or(WorldOp::Skip);
                    let ev = event_for_epistemic_mode(&frame, base_op, known_mode, turn_id, source_id);
                    return ExtractedStep09::Known(ev);
                }
            } else {
                // OUT-OF-VOCABULARY (OOV) FRAMING PREFIX!
                // If an explicit known training epistemic cue already appears in the MAIN clause
                // (e.g., "en realidad" / "quizá" / "ya no"), trust the explicit main-clause cue.
                if frame.has_known_main_corr {
                    let base_op = self.lookup_op(&frame).unwrap_or(WorldOp::Skip);
                    let ev = event_for_epistemic_mode(&frame, base_op, EpistemicMode::RetroCorrection, turn_id, source_id);
                    return ExtractedStep09::Known(ev);
                }
                if frame.has_known_main_mod {
                    let base_op = self.lookup_op(&frame).unwrap_or(WorldOp::Skip);
                    let ev = event_for_epistemic_mode(&frame, base_op, EpistemicMode::ModalRumor, turn_id, source_id);
                    return ExtractedStep09::Known(ev);
                }

                // Otherwise: NEVER silently assume Confirmed!
                // Open the bounded 3-Way Epistemic Frame Committee (gated by Entity/Relation relevance).
                let base_op = self.lookup_op(&frame).unwrap_or(WorldOp::Skip);
                let tri_events = build_tri_frame_events(&frame, base_op, turn_id, source_id);
                let sentence_arg_norms = Self::collect_arg_norms(&toks, &frame.core_verb);
                return ExtractedStep09::OovFrame {
                    frame_key: pref.key,
                    raw_frame: pref.raw,
                    tri_events,
                    sentence_arg_norms,
                };
            }
        }

        // 2. No framing prefix -> standard ALANA 0.8/0.9 main-clause path
        if frame.has_neg || frame.has_mod || frame.has_corr {
            let ev = frame_to_event(&frame, WorldOp::SetFact, turn_id, source_id);
            if frame.min_margin < self.low_margin_threshold && frame.lowest_tok_idx < roles.len() {
                let mut alt_roles = roles.clone();
                alt_roles[frame.lowest_tok_idx] = tags[frame.lowest_tok_idx].second_role;
                let alt_fr = assemble_frame_with_cues(
                    &toks,
                    &alt_roles,
                    &tags,
                    Some(&self.role_tagger.known_main_neg),
                    Some(&self.role_tagger.known_main_mod),
                    Some(&self.role_tagger.known_main_corr),
                );
                let alt_op = self.lookup_op(&alt_fr).unwrap_or(WorldOp::Skip);
                let alt_ev = frame_to_event(&alt_fr, alt_op, turn_id, source_id);
                if alt_ev != ev {
                    return ExtractedStep09::Ambiguous {
                        candidates: vec![ev, alt_ev],
                        tag: format!("low_margin@t{}", turn_id),
                    };
                }
            }
            return ExtractedStep09::Known(ev);
        }

        if frame.core_verb == "<no_pred>" {
            return ExtractedStep09::Known(Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint));
        }

        if let Some(op) = self.lookup_op(&frame) {
            let ev = frame_to_event(&frame, op, turn_id, source_id);
            ExtractedStep09::Known(ev)
        } else {
            let sentence_arg_norms = Self::collect_arg_norms(&toks, &frame.core_verb);
            let candidate_events = Self::build_unseen_pred_candidates(&frame, turn_id, source_id);
            ExtractedStep09::UnseenPredicate {
                pred_sig: frame.core_verb.clone(),
                candidate_events,
                sentence_arg_norms,
            }
        }
    }

    fn collect_arg_norms(toks: &[Token], core_verb: &str) -> Vec<String> {
        toks.iter()
            .filter(|t| {
                t.shape != 0
                    && t.in_sub == 0
                    && t.in_intro == 0
                    && !is_closed_class_es(&t.norm)
                    && t.norm != core_verb
            })
            .map(|t| t.norm.clone())
            .collect()
    }

    fn build_unseen_pred_candidates(
        frame: &ParsedFrame,
        turn_id: u32,
        source_id: u32,
    ) -> Vec<(WorldOp, Event)> {
        let cands = if frame.actor.is_some() && frame.object.is_some() && frame.recipient.is_some() {
            vec![WorldOp::Skip, WorldOp::Transfer]
        } else if frame.object.is_some() && (frame.actor.is_some() || frame.recipient.is_some()) {
            vec![WorldOp::Skip, WorldOp::SetFact, WorldOp::PickUp, WorldOp::DropFreeze]
        } else if frame.actor.is_some() && frame.loc_val.is_some() {
            vec![WorldOp::Skip, WorldOp::MoveFollow, WorldOp::SetFact]
        } else {
            vec![WorldOp::Skip, WorldOp::SetFact]
        };
        cands
            .into_iter()
            .map(|op| (op, frame_to_event(frame, op, turn_id, source_id)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus09::generate_train_bundle;

    #[test]
    fn test_framing_prefix_extractor_punct_and_complementizer() {
        let t1 = tokenize_spanish("Presuntamente, Renata tiene el sobre.");
        let p1 = extract_framing_prefix(&t1).expect("comma frame");
        assert_eq!(p1.key, "presuntamente");
        assert_eq!(p1.raw, "Presuntamente");

        let t2 = tokenize_spanish("A título de hipótesis: Renata vive en Córdoba.");
        let p2 = extract_framing_prefix(&t2).expect("colon frame");
        assert_eq!(p2.key, "a titulo de hipotesis");
        assert_eq!(p2.raw, "A título de hipótesis");

        let t3 = tokenize_spanish("Trascendió que Renata tiene el sobre.");
        let p3 = extract_framing_prefix(&t3).expect("complementizer frame");
        assert_eq!(p3.key, "trascendio que");
        assert_eq!(p3.raw, "Trascendió que");

        let t4 = tokenize_spanish("Se comenta que Renata vive en Córdoba.");
        let p4 = extract_framing_prefix(&t4).expect("se comenta que frame");
        assert_eq!(p4.key, "se comenta que");
        assert_eq!(p4.raw, "Se comenta que");

        // Subordinate clause must NOT be extracted as an epistemic intro prefix
        let t5 = tokenize_spanish("Aunque llovía en Sevilla, Carlos tiene el cuaderno.");
        assert!(extract_framing_prefix(&t5).is_none());

        // Plain declarative sentence has no framing prefix
        let t6 = tokenize_spanish("Carlos tiene el cuaderno.");
        assert!(extract_framing_prefix(&t6).is_none());
    }

    #[test]
    fn test_frame_lexicon_strictly_from_train_zero_leakage() {
        let tb = generate_train_bundle(20260701);
        let lex = FrameLexicon::from_train_sentences(&tb.role_sentences);
        assert_eq!(lex.lookup("actualizacion"), Some(EpistemicMode::Confirmed));
        assert_eq!(lex.lookup("registro"), Some(EpistemicMode::Confirmed));
        assert_eq!(lex.lookup("correccion"), Some(EpistemicMode::RetroCorrection));
        assert_eq!(lex.lookup("perdon"), Some(EpistemicMode::RetroCorrection));
        assert_eq!(lex.lookup("rectificacion"), Some(EpistemicMode::RetroCorrection));
        // Unseen prefixes must strictly be None (zero leakage!)
        assert_eq!(lex.lookup("segun rumores"), None);
        assert_eq!(lex.lookup("aclaracion retroactiva"), None);
        assert_eq!(lex.lookup("presuntamente"), None);
        assert_eq!(lex.lookup("fe de erratas"), None);
        assert_eq!(lex.lookup("trascendio que"), None);
    }
}
