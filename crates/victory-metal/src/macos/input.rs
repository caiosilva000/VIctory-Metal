use std::ffi::c_void;
use std::fs::OpenOptions;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::ptr::NonNull;

#[path = "../../../input_page.rs"]
mod page;

unsafe extern "C" {
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> i32;
}

pub(super) struct InputWriter(NonNull<page::InputPage>);

// SAFETY: the window owns the mapping and serializes all writes.
unsafe impl Send for InputWriter {}

impl InputWriter {
    pub(super) fn create(share: &Path) -> io::Result<Self> {
        let path = page::path(Some(share)).expect("share directory supplied");
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(path)?;
        file.set_len(page::LEN as u64)?;
        // SAFETY: the file has one full page and is opened read/write.
        let ptr = unsafe { mmap(std::ptr::null_mut(), page::LEN, 3, 1, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        let ptr = NonNull::new(ptr.cast::<page::InputPage>())
            .ok_or_else(|| io::Error::other("input mapping returned null"))?;
        // SAFETY: the mapping is page aligned and this host initializes it before use.
        unsafe { ptr.as_ptr().write(page::InputPage::new()) };
        Ok(Self(ptr))
    }

    pub(super) fn page(&self) -> &page::InputPage {
        // SAFETY: the initialized mapping lives as long as this writer.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for InputWriter {
    fn drop(&mut self) {
        self.page().focus(false);
        // SAFETY: this writer owns the mapping.
        unsafe { munmap(self.0.as_ptr().cast(), page::LEN) };
    }
}

pub(super) fn virtual_key(code: u16) -> Option<u8> {
    const LETTERS: [u16; 26] = [
        0, 11, 8, 2, 14, 3, 5, 4, 34, 38, 40, 37, 46, 45, 31, 35, 12, 15, 1, 17, 32, 9, 13, 7, 16,
        6,
    ];
    const DIGITS: [u16; 10] = [29, 18, 19, 20, 21, 23, 22, 26, 28, 25];
    Some(match code {
        0x24 | 0x4c => 0x0d,
        0x33 => 0x08,
        0x35 => 0x1b,
        0x30 => 0x09,
        0x31 => 0x20,
        0x7b => 0x25,
        0x7c => 0x27,
        0x7d => 0x28,
        0x7e => 0x26,
        _ => {
            if let Some(index) = LETTERS.iter().position(|&key| key == code) {
                b'A' + index as u8
            } else {
                b'0' + DIGITS.iter().position(|&key| key == code)? as u8
            }
        }
    })
}

pub(super) fn modifier(code: u16, flags: usize) -> Option<(u8, bool)> {
    // NX device-dependent bits distinguish each side when both are held.
    let (vk, mask) = match code {
        0x38 => (0xa0, 0x0002),
        0x3c => (0xa1, 0x0004),
        0x3b => (0xa2, 0x0001),
        0x3e => (0xa3, 0x2000),
        0x3a => (0xa4, 0x0020),
        0x3d => (0xa5, 0x0040),
        _ => return None,
    };
    Some((vk, flags & mask != 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_appkit_hardware_keys_to_win32() {
        for (code, vk) in [
            (0x24, 13),
            (0x4c, 13),
            (0x0d, b'W'),
            (0x00, b'A'),
            (0x12, b'1'),
            (0x1d, b'0'),
            (0x7e, 0x26),
            (0x33, 8),
        ] {
            assert_eq!(virtual_key(code), Some(vk));
        }
        assert_eq!(virtual_key(0x37), None);
        assert_eq!(modifier(0x38, 4), Some((0xa0, false)));
        assert_eq!(modifier(0x3c, 4), Some((0xa1, true)));
    }
}
