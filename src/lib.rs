//! GPU-accelerated Conway's Game of Life (and other Life-like rules) on Bevy.
//!
//! The simulation runs entirely in WGSL compute shaders; the board is drawn
//! straight from the same GPU buffer. The pure-Rust modules ([`rules`],
//! [`patterns`], [`cpu_ref`]) have no Bevy dependency and are unit-tested.

pub mod cpu_ref;
pub mod gpu;
pub mod library;
pub mod patterns;
pub mod rules;

#[cfg(not(target_arch = "wasm32"))]
mod app_icon;
mod capture;
mod input;
mod render;
mod simulation;
mod ui;

use bevy::{diagnostic::FrameTimeDiagnosticsPlugin, prelude::*};
use bevy_egui::EguiPlugin;

/// Reverse-DNS application ID, shared with the Linux desktop entry and metainfo.
pub const APP_ID: &str = "io.github.royvou.gameoflife";

/// WGSL source of the simulation kernels, exposed for the GPU test.
pub const LIFE_SHADER: &str = include_str!("shaders/life.wesl");

/// Builds and runs the application.
pub fn run() -> AppExit {
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Game of Life".into(),
                    // Wayland app ID and X11 WM_CLASS: matches the Linux .desktop entry.
                    name: Some(APP_ID.into()),
                    resolution: UVec2::new(1600, 1000).into(),
                    // On the web, draw into the page's canvas and follow its size.
                    #[cfg(target_arch = "wasm32")]
                    canvas: Some("#game".into()),
                    #[cfg(target_arch = "wasm32")]
                    fit_canvas_to_parent: true,
                    ..default()
                }),
                ..default()
            }),
            FrameTimeDiagnosticsPlugin::default(),
            EguiPlugin::default(),
            simulation::SimulationPlugin,
            render::GridRenderPlugin,
            input::InputPlugin,
            ui::UiPlugin,
            capture::CapturePlugin,
        ))
        .add_plugins(desktop_plugins)
        .run()
}

/// Plugins that only exist on desktop.
fn desktop_plugins(app: &mut App) {
    #[cfg(not(target_arch = "wasm32"))]
    app.add_plugins(app_icon::AppIconPlugin);
    #[cfg(target_arch = "wasm32")]
    let _ = app;
}
