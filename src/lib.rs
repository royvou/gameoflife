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

mod capture;
mod input;
mod render;
mod simulation;
mod ui;

use bevy::{diagnostic::FrameTimeDiagnosticsPlugin, prelude::*};
use bevy_egui::EguiPlugin;

/// WGSL source of the simulation kernels, exposed for the GPU test.
pub const LIFE_SHADER: &str = include_str!("shaders/life.wesl");

/// Builds and runs the application.
pub fn run() -> AppExit {
    App::new()
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Game of Life".into(),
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
        .run()
}
