//! Sets the window icon on desktop (title bar, taskbar, Alt-Tab on X11).
//!
//! Bevy has no window icon setting, so this goes through `winit` directly. The
//! Windows executable also embeds the icon (see `build.rs`), and Linux desktops
//! take it from the `.desktop` entry in `packaging/linux`.

use bevy::{
    asset::RenderAssetUsages,
    ecs::system::NonSendMarker,
    image::{CompressedImageFormats, Image, ImageSampler, ImageType},
    prelude::*,
    winit::WINIT_WINDOWS,
};

const ICON_PNG: &[u8] = include_bytes!("../assets/icons/icon-256.png");

pub struct AppIconPlugin;

impl Plugin for AppIconPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, set_window_icon);
    }
}

/// Runs until the window exists, then sets its icon once.
fn set_window_icon(_main_thread: NonSendMarker, mut done: Local<bool>) {
    if *done {
        return;
    }
    let Some(icon) = decode_icon() else {
        *done = true;
        return;
    };
    WINIT_WINDOWS.with_borrow(|windows| {
        for window in windows.windows.values() {
            window.set_window_icon(Some(icon.clone()));
            *done = true;
        }
    });
}

fn decode_icon() -> Option<winit::window::Icon> {
    let image = Image::from_buffer(
        ICON_PNG,
        ImageType::Extension("png"),
        CompressedImageFormats::NONE,
        true,
        ImageSampler::Default,
        RenderAssetUsages::MAIN_WORLD,
    )
    .inspect_err(|e| warn!("Could not decode the window icon: {e}"))
    .ok()?;
    let rgba = image.try_into_dynamic().ok()?.into_rgba8();
    let (width, height) = rgba.dimensions();
    winit::window::Icon::from_rgba(rgba.into_raw(), width, height)
        .inspect_err(|e| warn!("Invalid window icon: {e}"))
        .ok()
}
