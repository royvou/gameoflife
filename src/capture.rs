//! Screenshots: F12 saves one next to the working directory.
//!
//! Setting `GOL_CAPTURE=<file.png>` takes a screenshot after a few seconds and
//! then exits, which doubles as a headful smoke test.

use std::time::Duration;

use bevy::{
    prelude::*,
    render::view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
};

pub struct CapturePlugin;

impl Plugin for CapturePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, screenshot_key);
        #[cfg(not(target_arch = "wasm32"))]
        if let Ok(path) = std::env::var("GOL_CAPTURE") {
            app.insert_resource(AutoCapture {
                path,
                timer: Timer::new(Duration::from_secs(4), TimerMode::Once),
            })
            .add_systems(Update, auto_capture);
        }
    }
}

fn screenshot_key(keys: Res<ButtonInput<KeyCode>>, mut commands: Commands, mut count: Local<u32>) {
    if keys.just_pressed(KeyCode::F12) {
        *count += 1;
        let path = format!("gameoflife-{}.png", *count);
        info!("Saving screenshot to {path}");
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(path));
    }
}

#[derive(Resource)]
struct AutoCapture {
    path: String,
    timer: Timer,
}

fn auto_capture(time: Res<Time>, mut capture: ResMut<AutoCapture>, mut commands: Commands) {
    if capture.timer.tick(time.delta()).just_finished() {
        commands
            .spawn(Screenshot::primary_window())
            .observe(save_to_disk(capture.path.clone()))
            .observe(
                |_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    exit.write(AppExit::Success);
                },
            );
    }
}
