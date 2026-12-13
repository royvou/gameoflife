//! Control panel built with egui.

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    prelude::*,
    render::{
        gpu_readback::{ReadbackComplete, ReadbackOnce},
        storage::ShaderBuffer,
    },
};
use bevy_egui::{EguiContexts, EguiPrimaryContextPass, egui};

use crate::{
    gpu::CellLayout,
    input::{CameraRequest, Hover, Tool, Tools, fresh_board, stamp_indices},
    library::{Category, LIBRARY},
    patterns::Pattern,
    render::{Theme, ViewSettings},
    rules::{PRESETS, Rule},
    simulation::{
        GRID_SIZES, GridBuffers, MAX_AGES_SIDE, MAX_SPEED, MAX_STEPS_PER_FRAME, SimFrame,
        SimSettings, SimStats,
    },
};

/// Exports larger than this are copied to the clipboard but not shown inline.
const MAX_INLINE_EXPORT: usize = 256 * 1024;

pub struct UiPlugin;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiState>()
            .add_systems(EguiPrimaryContextPass, panel);
    }
}

#[derive(Resource)]
struct UiState {
    rule_text: String,
    rule_error: Option<String>,
    rle_text: String,
    rle_status: Option<Result<String, String>>,
    exporting: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            rule_text: Rule::CONWAY.to_string(),
            rule_error: None,
            rle_text: String::new(),
            rle_status: None,
            exporting: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn panel(
    mut commands: Commands,
    mut contexts: EguiContexts,
    mut state: ResMut<UiState>,
    mut settings: ResMut<SimSettings>,
    mut view: ResMut<ViewSettings>,
    mut tools: ResMut<Tools>,
    mut frame: ResMut<SimFrame>,
    mut grid: ResMut<GridBuffers>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut camera: ResMut<CameraRequest>,
    stats: Res<SimStats>,
    hover: Res<Hover>,
    diagnostics: Res<DiagnosticsStore>,
    time: Res<Time>,
) -> Result {
    let ctx = contexts.ctx_mut()?;
    ctx.set_theme(match view.theme {
        Theme::Dark => egui::Theme::Dark,
        Theme::Light => egui::Theme::Light,
    });

    egui::Window::new("Game of Life")
        .default_pos([12.0, 12.0])
        .default_width(280.0)
        .resizable(false)
        .show(ctx, |ui| {
            // --- Playback -------------------------------------------------
            ui.horizontal(|ui| {
                let label = if settings.running {
                    "⏸ Pause"
                } else {
                    "▶ Play"
                };
                if ui.button(label).on_hover_text("Space").clicked() {
                    settings.running = !settings.running;
                }
                if ui.button("⏭ Step").on_hover_text("N").clicked() {
                    frame.step(1);
                }
                if ui.button("Clear").on_hover_text("C").clicked() {
                    frame.clear();
                }
                if ui.button("Random").on_hover_text("R").clicked() {
                    frame.randomize(time.elapsed().as_nanos() as u32, settings.random_density);
                }
            });
            ui.add(
                egui::Slider::new(&mut settings.speed, 1.0..=MAX_SPEED)
                    .logarithmic(true)
                    .integer()
                    .suffix(" gen/s")
                    .text("Speed"),
            );
            ui.add(
                egui::Slider::new(&mut settings.max_steps_per_frame, 1..=MAX_STEPS_PER_FRAME)
                    .logarithmic(true)
                    .text("Max gens/frame"),
            )
            .on_hover_text(
                "Upper limit. The app also lowers this automatically when frames get slow, \
                 so large boards stay responsive.",
            );
            ui.add(
                egui::Slider::new(&mut settings.random_density, 0.01..=0.9)
                    .fixed_decimals(2)
                    .text("Random density"),
            );
            ui.horizontal(|ui| {
                ui.label("Engine");
                ui.selectable_value(&mut settings.layout, CellLayout::Ages, "Ages")
                    .on_hover_text(
                        "One byte per cell: remembers how long each cell has lived, \
                         for colour by age",
                    );
                let fast = ui
                    .selectable_value(&mut settings.layout, CellLayout::Bits, "Fast (1-bit)")
                    .on_hover_text(
                        "One bit per cell, 32 cells updated at once with bitwise logic \
                         and 4 generations per GPU pass. Much faster, allows 16384²; \
                         no ages.",
                    );
                if grid.size.x > MAX_AGES_SIDE {
                    settings.layout = CellLayout::Bits;
                    fast.on_hover_text("Boards above 8192² only fit in the fast engine");
                }
            });
            ui.checkbox(&mut settings.skip_idle, "Skip idle regions")
                .on_hover_text(
                    "Only compute tiles where something changed last generation \
                     (or next to one). Big win on sparse or settled boards.",
                );

            // --- Stats ----------------------------------------------------
            ui.separator();
            egui::Grid::new("stats").num_columns(2).show(ui, |ui| {
                let fps = diagnostics
                    .get(&FrameTimeDiagnosticsPlugin::FPS)
                    .and_then(|d| d.smoothed())
                    .unwrap_or_default();
                ui.label("Generation");
                ui.monospace(stats.generation.to_string());
                ui.end_row();
                ui.label("Population");
                ui.monospace(stats.population.to_string());
                ui.end_row();
                ui.label("Speed");
                ui.horizontal(|ui| {
                    ui.monospace(format!("{:.0} gen/s", stats.measured_speed));
                    if stats.gpu_limited {
                        ui.label(egui::RichText::new("GPU-limited").small().weak())
                            .on_hover_text(
                                "Running as fast as possible while keeping frames smooth",
                            );
                    }
                });
                ui.end_row();
                ui.label("Active area");
                let tiles = grid.tile_count().max(1);
                ui.monospace(format!(
                    "{:.1}%",
                    100.0 * f64::from(stats.changed_tiles.min(tiles)) / f64::from(tiles)
                ))
                .on_hover_text(
                    "Share of the board that changed in the last generation. With \
                     \"Skip idle regions\" only these areas (and their neighbours) are computed.",
                );
                ui.end_row();
                ui.label("Frame rate");
                ui.monospace(format!("{fps:.0} fps"));
                ui.end_row();
                ui.label("Cursor");
                ui.monospace(
                    hover
                        .cell
                        .map_or("—".into(), |c| format!("{}, {}", c.x, c.y)),
                );
                ui.end_row();
            });

            // --- Rule -----------------------------------------------------
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Rule");
                let edit =
                    ui.add(egui::TextEdit::singleline(&mut state.rule_text).desired_width(110.0));
                let submitted = edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if submitted || ui.button("Apply").clicked() {
                    match state.rule_text.parse::<Rule>() {
                        Ok(rule) => {
                            settings.rule = rule;
                            state.rule_text = rule.to_string();
                            state.rule_error = None;
                        }
                        Err(e) => state.rule_error = Some(e.to_string()),
                    }
                }
            });
            let current = PRESETS
                .iter()
                .find(|(_, r)| r.parse::<Rule>().ok() == Some(settings.rule))
                .map_or("Custom", |(name, _)| name);
            egui::ComboBox::from_id_salt("rule presets")
                .selected_text(current)
                .width(200.0)
                .show_ui(ui, |ui| {
                    for (name, text) in PRESETS {
                        let rule: Rule = text.parse().expect("preset rules are valid");
                        if ui
                            .selectable_label(settings.rule == rule, format!("{name}  {text}"))
                            .clicked()
                        {
                            settings.rule = rule;
                            state.rule_text = rule.to_string();
                            state.rule_error = None;
                        }
                    }
                });
            if let Some(err) = &state.rule_error {
                ui.colored_label(ui.visuals().error_fg_color, err);
            }

            // --- Tools ----------------------------------------------------
            ui.separator();
            ui.horizontal(|ui| {
                ui.selectable_value(&mut tools.tool, Tool::Draw, "✏ Draw")
                    .on_hover_text("1 (Shift erases)");
                ui.selectable_value(&mut tools.tool, Tool::Erase, "Erase")
                    .on_hover_text("2");
                ui.selectable_value(&mut tools.tool, Tool::Stamp, "⎘ Stamp")
                    .on_hover_text("3");
            });
            // --- Pattern library -------------------------------------------
            egui::CollapsingHeader::new("Patterns")
                .default_open(true)
                .show(ui, |ui| {
                    let mut chosen = None;
                    egui::ComboBox::from_id_salt("pattern")
                        .selected_text(tools.stamp.name.clone())
                        .width(230.0)
                        .height(420.0)
                        .show_ui(ui, |ui| {
                            for category in Category::ALL {
                                ui.label(egui::RichText::new(category.label()).small().strong());
                                for (i, entry) in LIBRARY.iter().enumerate() {
                                    if entry.category != category {
                                        continue;
                                    }
                                    let label = format!("{}  ·  {}", entry.name, entry.summary());
                                    if ui
                                        .selectable_label(tools.selected == Some(i), label)
                                        .on_hover_text(entry.description)
                                        .clicked()
                                    {
                                        chosen = Some(i);
                                    }
                                }
                            }
                        });
                    if let Some(i) = chosen {
                        tools.select(i);
                    }

                    ui.horizontal(|ui| {
                        pattern_preview(ui, &tools.stamp);
                        ui.vertical(|ui| {
                            let p = &tools.stamp;
                            if let Some(entry) = tools.selected.map(|i| &LIBRARY[i]) {
                                ui.strong(entry.summary());
                                ui.label(egui::RichText::new(entry.description).small());
                            }
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} cells, {}×{}",
                                    p.cells.len(),
                                    p.width,
                                    p.height
                                ))
                                .small()
                                .weak(),
                            );
                        });
                    });

                    ui.horizontal(|ui| {
                        if ui.button("⟳").on_hover_text("Rotate (T)").clicked() {
                            tools.stamp = tools.stamp.rotated_cw();
                        }
                        if ui
                            .button("Flip")
                            .on_hover_text("Flip horizontally (Y)")
                            .clicked()
                        {
                            tools.stamp = tools.stamp.flipped_h();
                        }
                        let centre = (grid.size / 2).as_ivec2();
                        if ui
                            .button("Place")
                            .on_hover_text("Add the pattern at the centre of the board")
                            .clicked()
                        {
                            for index in stamp_indices(&grid, &tools.stamp, centre) {
                                frame.set_cell(index, true);
                            }
                        }
                        if ui
                            .button("Fresh board")
                            .on_hover_text(
                                "Clear the board, place the pattern alone and zoom to it",
                            )
                            .clicked()
                        {
                            fresh_board(&mut frame, &grid, &tools, &mut camera);
                        }
                    });
                    ui.label(
                        egui::RichText::new("Stamp tool: click to place · [ ] browse")
                            .small()
                            .weak(),
                    );
                });

            // --- Board & view --------------------------------------------
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Board");
                let mut side = grid.size.x;
                egui::ComboBox::from_id_salt("board size")
                    .selected_text(format!("{side} × {side}"))
                    .show_ui(ui, |ui| {
                        for &s in GRID_SIZES {
                            let label = if s > MAX_AGES_SIDE {
                                format!("{s} × {s}  (fast engine)")
                            } else {
                                format!("{s} × {s}")
                            };
                            ui.selectable_value(&mut side, s, label);
                        }
                    });
                if side != grid.size.x {
                    grid.resize(side, &mut settings, &mut buffers);
                    frame.clear();
                    camera.fit = true;
                }
                if ui.button("Fit view").on_hover_text("F").clicked() {
                    camera.fit = true;
                }
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut view.grid_lines, "Grid lines");
                ui.add_enabled(
                    grid.layout == CellLayout::Ages,
                    egui::Checkbox::new(&mut view.age_colours, "Colour by age"),
                )
                .on_disabled_hover_text("The fast engine does not track ages");
            });
            ui.horizontal(|ui| {
                ui.label("Theme");
                ui.selectable_value(&mut view.theme, Theme::Dark, "Dark");
                ui.selectable_value(&mut view.theme, Theme::Light, "Light");
            });

            // --- RLE import / export -------------------------------------
            ui.separator();
            egui::CollapsingHeader::new("RLE import / export").show(ui, |ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut state.rle_text)
                        .code_editor()
                        .desired_rows(5)
                        .desired_width(f32::INFINITY)
                        .hint_text("Paste RLE here, or drop an .rle file on the window"),
                );
                ui.horizontal(|ui| {
                    if ui.button("Load as stamp").clicked() {
                        state.rle_status = Some(match Pattern::from_rle(&state.rle_text) {
                            Ok(p) => {
                                let msg = format!("Loaded {} ({} cells)", p.name, p.cells.len());
                                if let Some(rule) = p.rule {
                                    settings.rule = rule;
                                    state.rule_text = rule.to_string();
                                }
                                tools.set_stamp(p);
                                Ok(msg)
                            }
                            Err(e) => Err(e.to_string()),
                        });
                    }
                    let export =
                        ui.add_enabled(!state.exporting, egui::Button::new("Export board"));
                    if export.clicked() {
                        state.exporting = true;
                        request_export(&mut commands, &grid, settings.rule);
                    }
                });
                match &state.rle_status {
                    Some(Ok(msg)) => {
                        ui.label(msg);
                    }
                    Some(Err(msg)) => {
                        ui.colored_label(ui.visuals().error_fg_color, msg);
                    }
                    None => {}
                }
            });

            egui::CollapsingHeader::new("Controls").show(ui, |ui| {
                egui::Grid::new("controls").num_columns(2).show(ui, |ui| {
                    for (keys, action) in [
                        ("Left mouse", "Use tool"),
                        ("Shift + left", "Erase"),
                        ("Right / middle drag", "Pan"),
                        ("Wheel, Q / E", "Zoom"),
                        ("WASD / arrows", "Pan"),
                        ("Space", "Play / pause"),
                        ("N", "Step one generation"),
                        ("+ / -", "Faster / slower"),
                        ("C / R", "Clear / randomize"),
                        ("1 2 3", "Draw / erase / stamp"),
                        ("T / Y", "Rotate / flip stamp"),
                        ("[ / ]", "Previous / next pattern"),
                        ("F / G", "Fit view / grid lines"),
                    ] {
                        ui.monospace(keys);
                        ui.label(action);
                        ui.end_row();
                    }
                });
            });
        });

    Ok(())
}

/// Reads the whole board back from the GPU and converts it to RLE.
fn request_export(commands: &mut Commands, grid: &GridBuffers, rule: Rule) {
    let (size, layout) = (grid.size, grid.layout);
    commands
        .spawn((
            Name::new("Board export"),
            ReadbackOnce::buffer(grid.front.clone()),
        ))
        .observe(
            move |event: On<ReadbackComplete>,
                  mut state: ResMut<UiState>,
                  mut contexts: EguiContexts| {
                let live = GridBuffers::decode_live(size, layout, &event.data);
                let pattern = Pattern::from_cells("Exported board", live);
                state.exporting = false;
                if pattern.cells.is_empty() {
                    state.rle_status = Some(Err("The board is empty".into()));
                    return;
                }
                let rle = pattern.to_rle(rule);
                let summary = format!(
                    "Copied {} cells ({}×{}) to the clipboard",
                    pattern.cells.len(),
                    pattern.width,
                    pattern.height
                );
                if let Ok(ctx) = contexts.ctx_mut() {
                    ctx.copy_text(rle.clone());
                }
                state.rle_text = if rle.len() <= MAX_INLINE_EXPORT {
                    rle
                } else {
                    "(export too large to show here; it is on the clipboard)".into()
                };
                state.rle_status = Some(Ok(summary));
            },
        );
}

/// Small thumbnail of a pattern, scaled to fit.
fn pattern_preview(ui: &mut egui::Ui, pattern: &Pattern) {
    let size = egui::vec2(88.0, 66.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, ui.visuals().extreme_bg_color);
    if pattern.cells.is_empty() {
        return;
    }
    let inner = rect.shrink(6.0);
    let (w, h) = (pattern.width.max(1) as f32, pattern.height.max(1) as f32);
    let cell = (inner.width() / w).min(inner.height() / h).min(10.0);
    let origin = inner.center() - egui::vec2(w * cell, h * cell) / 2.0;
    // Leave a hairline gap between cells when there is room for it.
    let gap = if cell >= 4.0 { 1.0 } else { 0.0 };
    let colour = ui.visuals().strong_text_color();
    for &(x, y) in &pattern.cells {
        let min = origin + egui::vec2(x as f32 * cell, y as f32 * cell);
        painter.rect_filled(
            egui::Rect::from_min_size(
                min,
                egui::vec2(cell - gap, cell - gap).max(egui::vec2(1.0, 1.0)),
            ),
            0.0,
            colour,
        );
    }
}
