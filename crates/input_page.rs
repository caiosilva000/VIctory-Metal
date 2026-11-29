// Shared by the native host and Win64 guest. One writer, read-only readers.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

pub const LEN: usize = 4096;
const MAGIC: [u8; 4] = *b"VMIN";
const VERSION: u32 = 1;

#[repr(C, align(4096))]
pub struct InputPage {
    magic: [u8; 4],
    version: u32,
    seq: AtomicU64,
    focused: AtomicU32,
    vk_bits: [AtomicU64; 4],
}

const _: () = {
    assert!(std::mem::size_of::<InputPage>() == LEN);
    assert!(std::mem::align_of::<InputPage>() == LEN);
    assert!(std::mem::offset_of!(InputPage, seq) == 8);
    assert!(std::mem::offset_of!(InputPage, focused) == 16);
    assert!(std::mem::offset_of!(InputPage, vk_bits) == 24);
};

pub fn path(share: Option<&Path>) -> Option<PathBuf> {
    std::env::var_os("VICTORY_METAL_INPUT_PAGE")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| share.map(|dir| dir.join("input.v1.page")))
}

impl InputPage {
    #[cfg(target_os = "macos")]
    pub fn new() -> Self {
        Self {
            magic: MAGIC,
            version: VERSION.to_le(),
            seq: AtomicU64::new(0),
            focused: AtomicU32::new(0),
            vk_bits: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    #[cfg(windows)]
    pub fn valid(&self) -> bool {
        self.magic == MAGIC && u32::from_le(self.version) == VERSION
    }

    #[cfg(any(windows, test))]
    pub fn keys(&self) -> [u64; 4] {
        let before = u64::from_le(self.seq.load(SeqCst));
        if before & 1 != 0 || self.focused.load(SeqCst) != 1u32.to_le() {
            return [0; 4];
        }
        let bits = self
            .vk_bits
            .each_ref()
            .map(|word| u64::from_le(word.load(SeqCst)));
        if u64::from_le(self.seq.load(SeqCst)) == before {
            bits
        } else {
            [0; 4]
        }
    }

    #[cfg(target_os = "macos")]
    fn update(&self, write: impl FnOnce()) {
        let seq = u64::from_le(self.seq.load(SeqCst));
        self.seq.store(seq.wrapping_add(1).to_le(), SeqCst);
        write();
        self.seq.store(seq.wrapping_add(2).to_le(), SeqCst);
    }

    #[cfg(target_os = "macos")]
    pub fn focus(&self, focused: bool) {
        let value = u32::from(focused).to_le();
        if self.focused.load(SeqCst) != value {
            self.update(|| {
                self.focused.store(value, SeqCst);
                if !focused {
                    for word in &self.vk_bits {
                        word.store(0, SeqCst);
                    }
                }
            });
        }
    }

    #[cfg(target_os = "macos")]
    pub fn key(&self, vk: u8, pressed: bool) {
        if self.focused.load(SeqCst) == 0 {
            return;
        }
        let word = &self.vk_bits[usize::from(vk >> 6)];
        let old = u64::from_le(word.load(SeqCst));
        let mask = 1 << (vk & 63);
        let new = if pressed { old | mask } else { old & !mask };
        if new != old {
            self.update(|| word.store(new.to_le(), SeqCst));
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn input_page_clears_keys_on_focus_loss() {
        let page = InputPage::new();
        page.focus(true);
        page.key(13, true);
        assert_eq!(page.keys(), [1 << 13, 0, 0, 0]);
        page.key(13, false);
        assert_eq!(page.keys(), [0; 4]);
        page.key(255, true);
        assert_eq!(page.keys(), [0, 0, 0, 1 << 63]);
        page.focus(false);
        assert_eq!(page.keys(), [0; 4]);
        page.focus(true);
        assert_eq!(page.keys(), [0; 4]);
    }
}
