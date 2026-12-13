//! Embeds the icon and version information in the Windows executable, so
//! Explorer, the taskbar and the file's Properties dialog show them.

fn main() {
    println!("cargo:rerun-if-changed=assets/icons/icon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let mut res = winresource::WindowsResource::new();
    res.set_icon("assets/icons/icon.ico")
        .set("ProductName", "Game of Life")
        // Shown in Task Manager and the taskbar's jump list.
        .set("FileDescription", "Game of Life")
        .set("OriginalFilename", "gameoflife.exe")
        .set("InternalName", "gameoflife")
        .set("LegalCopyright", "Licensed under MIT or Apache-2.0");
    if let Err(e) = res.compile() {
        // Don't fail the build on machines without a resource compiler; the
        // app still works, just without an embedded icon.
        println!("cargo:warning=could not embed Windows resources: {e}");
    }
}
