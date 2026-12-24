//! ALANA 0.6 library root + zero-dependency WebAssembly (`wasm32-unknown-unknown`) C-ABI.
pub mod alana04_core;
pub mod alana06_lm;
pub mod circuits;
pub mod compact_table;
pub mod hash_sha;

#[cfg(target_arch = "wasm32")]
mod wasm_exports {
    use std::cell::RefCell;
    use crate::alana06_lm::AlanaBundle;
    use crate::hash_sha::json_escape;

    thread_local! {
        static MODEL: RefCell<Option<AlanaBundle>> = const { RefCell::new(None) };
        static LAST_OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    fn set_out(s: String) -> u32 {
        let bytes = s.into_bytes();
        let len = bytes.len() as u32;
        LAST_OUT.with(|cell| {
            *cell.borrow_mut() = bytes;
        });
        len
    }

    #[no_mangle]
    pub extern "C" fn alana_alloc(len: usize) -> *mut u8 {
        let mut buf = Vec::<u8>::with_capacity(len);
        let ptr = buf.as_mut_ptr();
        std::mem::forget(buf);
        ptr
    }

    #[no_mangle]
    pub extern "C" fn alana_dealloc(ptr: *mut u8, len: usize) {
        unsafe {
            let _ = Vec::from_raw_parts(ptr, 0, len);
        }
    }

    #[no_mangle]
    pub extern "C" fn alana_out_ptr() -> *const u8 {
        LAST_OUT.with(|cell| cell.borrow().as_ptr())
    }

    #[no_mangle]
    pub extern "C" fn alana_load_model(ptr: *const u8, len: usize) -> u32 {
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        match AlanaBundle::from_bytes(slice) {
            Ok(bundle) => {
                let info = format!(
                    "{{\"ok\":true,\"name\":{},\"entries\":{},\"mem_bytes\":{},\"has_nolobo\":{},\"has_kn\":{},\"has_04\":{}}}",
                    json_escape(&bundle.meta_name),
                    bundle.memory.total_entries(),
                    bundle.memory.total_bytes(),
                    bundle.nolobo_forests.is_some(),
                    bundle.kn_ref.is_some(),
                    bundle.alana04.is_some()
                );
                MODEL.with(|m| *m.borrow_mut() = Some(bundle));
                set_out(info)
            }
            Err(e) => set_out(format!("{{\"ok\":false,\"error\":{}}}", json_escape(&e))),
        }
    }

    #[no_mangle]
    pub extern "C" fn alana_generate(
        ptr: *const u8,
        len: usize,
        max_bytes: u32,
        temp_x100: u32,
        top_p_x100: u32,
        seed: u32,
        use_episodic: u32,
        use_lobo: u32,
    ) -> u32 {
        let pure_int = if temp_x100 == 100 && top_p_x100 >= 100 { 1 } else { 0 };
        alana_generate_v2(
            ptr,
            len,
            max_bytes,
            temp_x100,
            top_p_x100,
            seed,
            use_episodic,
            use_lobo,
            pure_int,
        )
    }

    #[no_mangle]
    pub extern "C" fn alana_generate_v2(
        ptr: *const u8,
        len: usize,
        max_bytes: u32,
        temp_x100: u32,
        top_p_x100: u32,
        seed: u32,
        use_episodic: u32,
        use_lobo: u32,
        pure_int: u32,
    ) -> u32 {
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        let prompt = String::from_utf8_lossy(slice);
        let res = MODEL.with(|m| {
            if let Some(ref b) = *m.borrow() {
                b.generate_json_ex(
                    &prompt,
                    max_bytes as usize,
                    (temp_x100 as f64) / 100.0,
                    (top_p_x100 as f64) / 100.0,
                    seed as u64,
                    use_episodic != 0,
                    use_lobo != 0,
                    pure_int != 0,
                )
            } else {
                "{\"error\":\"model not loaded\"}".to_string()
            }
        });
        set_out(res)
    }

    #[no_mangle]
    pub extern "C" fn alana_score_text(
        ptr: *const u8,
        len: usize,
        use_episodic: u32,
        use_lobo: u32,
    ) -> u32 {
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        let text = String::from_utf8_lossy(slice);
        let res = MODEL.with(|m| {
            if let Some(ref b) = *m.borrow() {
                b.score_text_json(&text, use_episodic != 0, use_lobo != 0)
            } else {
                "{\"error\":\"model not loaded\"}".to_string()
            }
        });
        set_out(res)
    }

    #[no_mangle]
    pub extern "C" fn alana_restore04(ptr: *const u8, len: usize, use_episodic: u32) -> u32 {
        let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
        let text = String::from_utf8_lossy(slice);
        let res = MODEL.with(|m| {
            if let Some(ref b) = *m.borrow() {
                if let Some(ref m04) = b.alana04 {
                    m04.restore_text_json(&text, use_episodic != 0)
                } else {
                    "{\"error\":\"alana04 not bundled\"}".to_string()
                }
            } else {
                "{\"error\":\"model not loaded\"}".to_string()
            }
        });
        set_out(res)
    }
}
