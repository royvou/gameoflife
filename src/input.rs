//! Camera navigation and editing tools (draw, erase, stamp patterns).

use bevy::{
    input::mouse::{MouseScrollUnit, MouseWheel},
    prelude::*,
    window::{FileDragAndDrop, PrimaryWindow},
};
use bevy_egui::input::{egui_wants_any_keyboard_input, egui_wants_any_pointer_input};

use crate::{
    library::LIBRARY,
    patterns::Pattern,
    render::ViewSettings,
    simulation::{GridBuffers, MAX_SPEED, SimFrame, SimSettings},
};

pub struct InputPlugin;

impl Plugin for InputPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Tools>()
            .init_resource::<Hover>()
            .init_resource::<CameraRequest>()
            .add_systems(Startup, spawn_camera)
            .add_systems(
                Update,
                (
                    startup_pattern
                        .run_if(run_once)
                        .after(crate::simulation::SimSet::Clock),
                    update_hover,
                    (zoom, pan, use_tool).run_if(not(egui_wants_any_pointer_input)),
                    shortcuts.run_if(not(egui_wants_any_keyboard_input)),
                    load_dropped_files,
                    apply_camera_request,
                    draw_previews,
                )
                    .chain(),
            );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tool {
    #[default]
    Draw,
    Erase,
    Stamp,
}

#[derive(Resource)]
pub struct Tools {
    pub tool: Tool,
    /// Index into [`LIBRARY`] when the stamp came from the library.
    pub selected: Option<usize>,
    /// Pattern placed by [`Tool::Stamp`] (already rotated/flipped).
    pub stamp: Pattern,
    /// Last cell painted while dragging, to draw continuous lines.
    last_cell: Option<IVec2>,
}

impl Default for Tools {
    fn default() -> Self {
        let glider = LIBRARY.iter().position(|e| e.name == "Glider").unwrap_or(0);
        Self {
            tool: Tool::Draw,
            selected: Some(glider),
            stamp: LIBRARY[glider].pattern(),
            last_cell: None,
        }
    }
}

impl Tools {
    /// Uses a pattern that is not from the library (for example imported RLE).
    pub fn set_stamp(&mut self, pattern: Pattern) {
        self.stamp = pattern;
        self.selected = None;
        self.tool = Tool::Stamp;
    }

    /// Picks library entry `index` as the stamp.
    pub fn select(&mut self, index: usize) {
        self.stamp = LIBRARY[index].pattern();
        self.selected = Some(index);
        self.tool = Tool::Stamp;
    }

    /// Moves through the library (wrapping), for keyboard browsing.
    pub fn cycle(&mut self, delta: isize) {
        let len = LIBRARY.len() as isize;
        let current = self.selected.map_or(-1, |i| i as isize);
        self.select((current + delta).rem_euclid(len) as usize);
    }
}

/// Cell under the cursor, if it is over the board.
#[derive(Resource, Default)]
pub struct Hover {
    pub cell: Option<IVec2>,
    pub world: Option<Vec2>,
}

/// Camera changes requested from the UI or shortcuts.
#[derive(Resource, Default)]
pub struct CameraRequest {
    pub fit: bool,
    /// Zoom so a region of this many cells, centred on the board, fills the view.
    pub focus: Option<Vec2>,
}

fn spawn_camera(mut commands: Commands, mut request: ResMut<CameraRequest>) {
    commands.spawn((Name::new("Camera"), Camera2d));
    request.fit = true;
}

/// World position (one unit per cell, board centred on the origin) -> cell coordinates.
pub fn world_to_cell(world: Vec2, size: UVec2) -> IVec2 {
    let half = size.as_vec2() / 2.0;
    IVec2::new(
        (world.x + half.x).floor() as i32,
        (half.y - world.y).floor() as i32,
    )
}

/// Cell coordinates -> world position of the cell centre.
pub fn cell_to_world(cell: IVec2, size: UVec2) -> Vec2 {
    let half = size.as_vec2() / 2.0;
    Vec2::new(cell.x as f32 + 0.5 - half.x, half.y - cell.y as f32 - 0.5)
}

fn orthographic(projection: &mut Projection) -> &mut OrthographicProjection {
    match projection {
        Projection::Orthographic(o) => o,
        _ => unreachable!("the 2D camera always uses an orthographic projection"),
    }
}

/// Converts a cursor position to world space for the given camera state.
/// Done by hand (instead of `viewport_to_world_2d`) so it is correct even
/// right after the camera moved in the same frame.
fn cursor_to_world(cursor: Vec2, window: &Window, camera: &Transform, scale: f32) -> Vec2 {
    let offset = (cursor - window.size() / 2.0) * Vec2::new(1.0, -1.0);
    camera.translation.truncate() + offset * scale
}

fn update_hover(
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&Transform, &Projection), With<Camera2d>>,
    grid: Res<GridBuffers>,
    mut hover: ResMut<Hover>,
) {
    let (transform, projection) = *camera;
    let Projection::Orthographic(ortho) = projection else {
        return;
    };
    hover.world = window
        .cursor_position()
        .map(|c| cursor_to_world(c, &window, transform, ortho.scale));
    hover.cell = hover
        .world
        .map(|w| world_to_cell(w, grid.size))
        .filter(|&c| grid.index(c).is_some());
}

fn zoom_limits(window: &Window, size: UVec2) -> (f32, f32) {
    let fit = (size.as_vec2() / window.size().max(Vec2::ONE)).max_element();
    (1.0 / 64.0, (fit * 4.0).max(1.0))
}

fn zoom(
    mut wheel: MessageReader<MouseWheel>,
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&mut Transform, &mut Projection), With<Camera2d>>,
    grid: Res<GridBuffers>,
) {
    let mut notches: f32 = wheel
        .read()
        .map(|w| match w.unit {
            MouseScrollUnit::Line => w.y,
            MouseScrollUnit::Pixel => w.y / 60.0,
        })
        .sum();
    // Keyboard zoom: Q out, E in (centred on the screen).
    let key_dir = f32::from(keys.pressed(KeyCode::KeyE)) - f32::from(keys.pressed(KeyCode::KeyQ));
    notches += key_dir * time.delta_secs() * 8.0;
    if notches == 0.0 {
        return;
    }

    let (mut transform, mut projection) = camera.into_inner();
    let ortho = orthographic(&mut projection);
    let (min, max) = zoom_limits(&window, grid.size);
    let new_scale = (ortho.scale * 0.85f32.powf(notches)).clamp(min, max);

    // Keep the point under the cursor fixed while zooming.
    let anchor = window
        .cursor_position()
        .filter(|_| key_dir == 0.0)
        .unwrap_or(window.size() / 2.0);
    let before = cursor_to_world(anchor, &window, &transform, ortho.scale);
    let after = cursor_to_world(anchor, &window, &transform, new_scale);
    transform.translation += (before - after).extend(0.0);
    ortho.scale = new_scale;
}

fn pan(
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&mut Transform, &Projection), With<Camera2d>>,
    mut last_cursor: Local<Option<Vec2>>,
) {
    let (mut transform, projection) = camera.into_inner();
    let Projection::Orthographic(ortho) = projection else {
        return;
    };

    // Drag with the right or middle mouse button.
    let dragging = mouse.any_pressed([MouseButton::Right, MouseButton::Middle]);
    let cursor = window.cursor_position();
    if dragging && let (Some(now), Some(before)) = (cursor, *last_cursor) {
        let delta = (now - before) * Vec2::new(-1.0, 1.0) * ortho.scale;
        transform.translation += delta.extend(0.0);
    }
    *last_cursor = if dragging { cursor } else { None };

    // WASD / arrow keys.
    let axis = |neg: [KeyCode; 2], pos: [KeyCode; 2]| {
        f32::from(keys.any_pressed(pos)) - f32::from(keys.any_pressed(neg))
    };
    let dir = Vec2::new(
        axis(
            [KeyCode::KeyA, KeyCode::ArrowLeft],
            [KeyCode::KeyD, KeyCode::ArrowRight],
        ),
        axis(
            [KeyCode::KeyS, KeyCode::ArrowDown],
            [KeyCode::KeyW, KeyCode::ArrowUp],
        ),
    );
    if dir != Vec2::ZERO {
        let speed = window.height() * 0.8 * ortho.scale;
        transform.translation += (dir.normalize() * speed * time.delta_secs()).extend(0.0);
    }
}

/// Cells on the line between two cells (Bresenham), so fast strokes have no gaps.
fn line_cells(a: IVec2, b: IVec2) -> impl Iterator<Item = IVec2> {
    let d = (b - a).abs();
    let s = (b - a).signum();
    let mut p = a;
    let mut err = d.x - d.y;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let out = p;
        if p == b {
            done = true;
        } else {
            let e2 = 2 * err;
            if e2 > -d.y {
                err -= d.y;
                p.x += s.x;
            }
            if e2 < d.x {
                err += d.x;
                p.y += s.y;
            }
        }
        Some(out)
    })
}

/// Top-left cell of a stamp centred on `cell`.
fn stamp_origin(cell: IVec2, pattern: &Pattern) -> IVec2 {
    cell - IVec2::new(pattern.width as i32 / 2, pattern.height as i32 / 2)
}

/// Clears the board, places the current stamp alone at the centre and zooms to it.
pub fn fresh_board(
    frame: &mut SimFrame,
    grid: &GridBuffers,
    tools: &Tools,
    camera: &mut CameraRequest,
) {
    frame.clear();
    for index in stamp_indices(grid, &tools.stamp, (grid.size / 2).as_ivec2()) {
        frame.set_cell(index, true);
    }
    camera.focus = Some(Vec2::new(
        tools.stamp.width as f32,
        tools.stamp.height as f32,
    ));
}

/// Starts on a fresh board with a library pattern, chosen by name with
/// `GOL_PATTERN=<name>` on desktop or `?pattern=<name>` in the web page URL.
fn startup_pattern(
    mut frame: ResMut<SimFrame>,
    grid: Res<GridBuffers>,
    mut tools: ResMut<Tools>,
    mut camera: ResMut<CameraRequest>,
) {
    let Some(name) = requested_pattern() else {
        return;
    };
    match LIBRARY
        .iter()
        .position(|e| e.name.eq_ignore_ascii_case(name.trim()))
    {
        Some(i) => {
            tools.select(i);
            fresh_board(&mut frame, &grid, &tools, &mut camera);
        }
        None => warn!("No library pattern named {name:?}"),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn requested_pattern() -> Option<String> {
    std::env::var("GOL_PATTERN").ok()
}

#[cfg(target_arch = "wasm32")]
fn requested_pattern() -> Option<String> {
    let search = web_sys::window()?.location().search().ok()?;
    web_sys::UrlSearchParams::new_with_str(&search)
        .ok()?
        .get("pattern")
}

/// Board cell indices covered by `pattern` centred on `cell` (clipped to the board).
pub fn stamp_indices<'a>(
    grid: &'a GridBuffers,
    pattern: &'a Pattern,
    cell: IVec2,
) -> impl Iterator<Item = u32> + 'a {
    let origin = stamp_origin(cell, pattern);
    pattern
        .cells
        .iter()
        .filter_map(move |&(x, y)| grid.index(origin + IVec2::new(x as i32, y as i32)))
}

fn use_tool(
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    hover: Res<Hover>,
    grid: Res<GridBuffers>,
    mut tools: ResMut<Tools>,
    mut frame: ResMut<SimFrame>,
) {
    if !mouse.pressed(MouseButton::Left) {
        tools.last_cell = None;
        return;
    }
    // Hold Shift to erase with the draw tool.
    let shift = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]);
    let Some(world) = hover.world else { return };
    let cell = world_to_cell(world, grid.size);

    match tools.tool {
        Tool::Draw | Tool::Erase => {
            let alive = tools.tool == Tool::Draw && !shift;
            let from = tools.last_cell.unwrap_or(cell);
            for c in line_cells(from, cell) {
                if let Some(index) = grid.index(c) {
                    frame.set_cell(index, alive);
                }
            }
            tools.last_cell = Some(cell);
        }
        Tool::Stamp => {
            if mouse.just_pressed(MouseButton::Left) {
                for index in stamp_indices(&grid, &tools.stamp, cell) {
                    frame.set_cell(index, true);
                }
            }
        }
    }
}

fn shortcuts(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut settings: ResMut<SimSettings>,
    mut view: ResMut<ViewSettings>,
    mut frame: ResMut<SimFrame>,
    mut tools: ResMut<Tools>,
    mut camera: ResMut<CameraRequest>,
) {
    for key in keys.get_just_pressed() {
        match key {
            KeyCode::Space => settings.running = !settings.running,
            KeyCode::KeyN | KeyCode::Period => frame.step(1),
            KeyCode::KeyC => frame.clear(),
            KeyCode::KeyR => {
                frame.randomize(time.elapsed().as_nanos() as u32, settings.random_density)
            }
            KeyCode::KeyF => camera.fit = true,
            KeyCode::KeyG => view.grid_lines = !view.grid_lines,
            KeyCode::Digit1 => tools.tool = Tool::Draw,
            KeyCode::Digit2 => tools.tool = Tool::Erase,
            KeyCode::Digit3 => tools.tool = Tool::Stamp,
            KeyCode::KeyT => tools.stamp = tools.stamp.rotated_cw(),
            KeyCode::KeyY => tools.stamp = tools.stamp.flipped_h(),
            KeyCode::BracketLeft => tools.cycle(-1),
            KeyCode::BracketRight => tools.cycle(1),
            KeyCode::Equal | KeyCode::NumpadAdd => {
                settings.speed = (settings.speed * 2.0).min(MAX_SPEED)
            }
            KeyCode::Minus | KeyCode::NumpadSubtract => {
                settings.speed = (settings.speed / 2.0).max(1.0)
            }
            _ => {}
        }
    }
}

/// Dropping an `.rle` file on the window loads it as the stamp pattern.
fn load_dropped_files(mut drops: MessageReader<FileDragAndDrop>, mut tools: ResMut<Tools>) {
    for drop in drops.read() {
        let FileDragAndDrop::DroppedFile { path_buf, .. } = drop else {
            continue;
        };
        #[cfg(not(target_arch = "wasm32"))]
        match std::fs::read_to_string(path_buf)
            .map_err(|e| e.to_string())
            .and_then(|text| crate::patterns::Pattern::from_rle(&text).map_err(|e| e.to_string()))
        {
            Ok(mut pattern) => {
                if pattern.name == "Imported pattern"
                    && let Some(stem) = path_buf.file_stem()
                {
                    pattern.name = stem.to_string_lossy().into_owned();
                }
                info!("Loaded {} ({} cells)", pattern.name, pattern.cells.len());
                tools.set_stamp(pattern);
            }
            Err(e) => warn!("Could not load {}: {e}", path_buf.display()),
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (path_buf, &mut tools);
    }
}

fn apply_camera_request(
    mut request: ResMut<CameraRequest>,
    window: Single<&Window, With<PrimaryWindow>>,
    camera: Single<(&mut Transform, &mut Projection), With<Camera2d>>,
    grid: Res<GridBuffers>,
) {
    let region = if std::mem::take(&mut request.fit) {
        grid.size.as_vec2() * 1.05
    } else if let Some(size) = request.focus.take() {
        // Leave plenty of room around a pattern so its evolution stays in view.
        (size.max(Vec2::splat(16.0)) * 3.0).min(grid.size.as_vec2() * 1.05)
    } else {
        return;
    };
    let (mut transform, mut projection) = camera.into_inner();
    orthographic(&mut projection).scale = (region / window.size().max(Vec2::ONE)).max_element();
    transform.translation = Vec3::ZERO;
}

/// Ghost of the stamp under the cursor and an outline of the hovered cell.
fn draw_previews(
    mut gizmos: Gizmos,
    tools: Res<Tools>,
    hover: Res<Hover>,
    grid: Res<GridBuffers>,
    view: Res<ViewSettings>,
) {
    let Some(world) = hover.world else { return };
    let cell = world_to_cell(world, grid.size);
    let colour = match view.theme {
        crate::render::Theme::Dark => Color::srgba(1.0, 0.85, 0.3, 0.9),
        crate::render::Theme::Light => Color::srgba(0.85, 0.3, 0.0, 0.9),
    };

    match tools.tool {
        Tool::Draw | Tool::Erase => {
            if grid.index(cell).is_some() {
                gizmos.rect_2d(
                    Isometry2d::from_translation(cell_to_world(cell, grid.size)),
                    Vec2::ONE,
                    colour,
                );
            }
        }
        Tool::Stamp => {
            let p = &tools.stamp;
            let origin = stamp_origin(cell, p);
            let size = Vec2::new(p.width as f32, p.height as f32);
            let top_left = cell_to_world(origin, grid.size) + Vec2::new(-0.5, 0.5);
            let centre = top_left + Vec2::new(size.x, -size.y) / 2.0;
            gizmos.rect_2d(
                Isometry2d::from_translation(centre),
                size,
                colour.with_alpha(0.5),
            );
            if p.cells.len() <= 4_000 {
                for &(x, y) in &p.cells {
                    let c = origin + IVec2::new(x as i32, y as i32);
                    gizmos.rect_2d(
                        Isometry2d::from_translation(cell_to_world(c, grid.size)),
                        Vec2::splat(0.8),
                        colour,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_world_round_trip() {
        let size = UVec2::new(64, 32);
        for cell in [IVec2::new(0, 0), IVec2::new(63, 31), IVec2::new(10, 20)] {
            assert_eq!(world_to_cell(cell_to_world(cell, size), size), cell);
        }
        // Top-left corner of the board is cell (0, 0).
        assert_eq!(world_to_cell(Vec2::new(-31.9, 15.9), size), IVec2::ZERO);
    }

    #[test]
    fn lines_are_continuous() {
        let cells: Vec<_> = line_cells(IVec2::new(0, 0), IVec2::new(5, 2)).collect();
        assert_eq!(cells.first(), Some(&IVec2::new(0, 0)));
        assert_eq!(cells.last(), Some(&IVec2::new(5, 2)));
        for pair in cells.windows(2) {
            let d = (pair[1] - pair[0]).abs();
            assert!(d.x <= 1 && d.y <= 1);
        }
        assert_eq!(line_cells(IVec2::ONE, IVec2::ONE).count(), 1);
    }
}
