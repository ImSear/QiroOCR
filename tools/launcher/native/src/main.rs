#![windows_subsystem = "windows"]

use std::env;
use std::ffi::OsString;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;

#[link(name = "user32")]
extern "system" {
    fn MessageBoxW(hwnd: *mut core::ffi::c_void, text: *const u16, caption: *const u16, utype: u32) -> i32;
}

#[link(name = "kernel32")]
extern "system" {
    fn AttachConsole(dw_process_id: u32) -> i32;
}

fn to_wide(s: &str) -> Vec<u16> {
    OsString::from(s)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn show_error(msg: &str) {
    let text = to_wide(msg);
    let title = to_wide("QiroOCR");
    unsafe {
        MessageBoxW(core::ptr::null_mut(), text.as_ptr(), title.as_ptr(), 0x10);
    }
}

fn find_python(root: &Path, console: bool) -> Option<PathBuf> {
    let exe = if console { "python.exe" } else { "pythonw.exe" };
    let candidates = [
        root.join("venv-gpu").join("Scripts").join(exe),
        root.join("venv-cpu").join("Scripts").join(exe),
        root.join("venv").join("Scripts").join(exe),
        root.join("python").join(exe),
        root.join("venv-gpu").join("Scripts").join("python.exe"),
        root.join("venv-cpu").join("Scripts").join("python.exe"),
        root.join("venv").join("Scripts").join("python.exe"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn main() -> ExitCode {
    let exe_path = match env::current_exe() {
        Ok(p) => p,
        Err(err) => {
            show_error(&format!("Could not locate QiroOCR executable:\n{err}"));
            return ExitCode::from(1);
        }
    };
    let root = exe_path.parent().unwrap_or_else(|| Path::new("."));
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    let is_cli = args.iter().any(|a| a == "--cli");

    let Some(python) = find_python(root, is_cli) else {
        show_error(
            "Python environment not found.\n\nExpected venv-gpu or venv-cpu next to QiroOCR.exe.\nRe-run the installer or setup script.",
        );
        return ExitCode::from(1);
    };

    let mut cmd = Command::new(&python);
    cmd.current_dir(root)
        .arg("-m")
        .arg("qiroocr")
        .args(&args)
        .env("PYTHONPATH", root.join("src"))
        .env("PYTHONUTF8", "1")
        .env("QIROOCR_LAUNCHER", &exe_path);

    if is_cli {
        unsafe {
            AttachConsole(ATTACH_PARENT_PROCESS);
        }
        match cmd.status() {
            Ok(status) => ExitCode::from(status.code().unwrap_or(1) as u8),
            Err(err) => {
                eprintln!("Failed to launch QiroOCR CLI: {err}");
                ExitCode::from(1)
            }
        }
    } else {
        cmd.creation_flags(CREATE_NO_WINDOW);
        match cmd.spawn() {
            Ok(_child) => ExitCode::SUCCESS,
            Err(err) => {
                show_error(&format!("Failed to launch QiroOCR:\n{err}"));
                ExitCode::from(1)
            }
        }
    }
}
