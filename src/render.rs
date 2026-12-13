//! Draws the board: one quad covering the whole grid, shaded by `grid.wesl`
//! directly from the simulation's cell buffer (no CPU copies).

use bevy::{
    asset::embedded_asset,
    prelude::*,
    reflect::TypePath,
    render::{
        render_resource::{AsBindGroup, ShaderType},
        storage::ShaderBuffer,
    },
    shader::ShaderRef,
    sprite_render::{Material2d, Material2dPlugin},
};

use crate::{gpu::CellLayout, simulation::GridBuffers};

const SHADER_PATH: &str = "embedded://gameoflife/shaders/grid.wesl";

pub struct GridRenderPlugin;

impl Plugin for GridRenderPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/grid.wesl");
        app.add_plugins(Material2dPlugin::<GridMaterial>::default())
            .init_resource::<ViewSettings>()
            .add_systems(Startup, spawn_grid)
            .add_systems(PostUpdate, sync_grid);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Theme {
    #[default]
    Dark,
    Light,
}

impl Theme {
    pub fn palette(self) -> Palette {
        let c = |r, g, b| Color::srgb_u8(r, g, b).to_linear();
        match self {
            Theme::Dark => Palette {
                alive_young: c(0x7e, 0xe8, 0xfa),
                alive_old: c(0x8b, 0x5c, 0xf6),
                dead: c(0x0d, 0x11, 0x17),
                grid_line: Color::srgba(1.0, 1.0, 1.0, 0.07).to_linear(),
                outside: Color::srgb_u8(0x03, 0x04, 0x07),
            },
            Theme::Light => Palette {
                alive_young: c(0x11, 0x18, 0x27),
                alive_old: c(0x25, 0x63, 0xeb),
                dead: c(0xfa, 0xfa, 0xf9),
                grid_line: Color::srgba(0.0, 0.0, 0.0, 0.08).to_linear(),
                outside: Color::srgb_u8(0xc9, 0xcd, 0xd3),
            },
        }
    }
}

pub struct Palette {
    pub alive_young: LinearRgba,
    pub alive_old: LinearRgba,
    pub dead: LinearRgba,
    pub grid_line: LinearRgba,
    /// Clear colour around the board, so the hard border is visible.
    pub outside: Color,
}

/// Display options edited from the UI.
#[derive(Resource, Debug, Clone, PartialEq)]
pub struct ViewSettings {
    pub theme: Theme,
    pub grid_lines: bool,
    pub age_colours: bool,
    /// Generations for a cell to fade from the "young" to the "old" colour.
    pub age_span: f32,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            theme: Theme::Dark,
            grid_lines: true,
            age_colours: true,
            age_span: 60.0,
        }
    }
}

/// Must match `GridView` in `grid.wesl`.
#[derive(ShaderType, Clone, Copy, Debug)]
pub struct GridView {
    alive_young: LinearRgba,
    alive_old: LinearRgba,
    dead: LinearRgba,
    grid_line: LinearRgba,
    size: UVec2,
    age_span: f32,
    flags: u32,
}

impl GridView {
    fn new(view: &ViewSettings, grid: &GridBuffers) -> Self {
        let p = view.theme.palette();
        Self {
            alive_young: p.alive_young,
            alive_old: p.alive_old,
            dead: p.dead,
            grid_line: p.grid_line,
            size: grid.size,
            age_span: view.age_span.max(1.0),
            flags: u32::from(view.grid_lines)
                | (u32::from(view.age_colours) << 1)
                | (u32::from(grid.layout == CellLayout::Bits) << 2),
        }
    }
}

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct GridMaterial {
    #[uniform(0)]
    view: GridView,
    #[storage(1, read_only)]
    cells: Handle<ShaderBuffer>,
}

impl Material2d for GridMaterial {
    fn fragment_shader() -> ShaderRef {
        SHADER_PATH.into()
    }
}

/// Marker for the board quad.
#[derive(Component)]
pub struct GridQuad;

fn spawn_grid(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<GridMaterial>>,
    grid: Res<GridBuffers>,
    view: Res<ViewSettings>,
) {
    commands.insert_resource(ClearColor(view.theme.palette().outside));
    commands.spawn((
        Name::new("Board"),
        GridQuad,
        Mesh2d(meshes.add(Rectangle::new(1.0, 1.0))),
        MeshMaterial2d(materials.add(GridMaterial {
            view: GridView::new(&view, &grid),
            cells: grid.front.clone(),
        })),
        // One world unit per cell, centred on the origin.
        Transform::from_scale(grid.size.as_vec2().extend(1.0)),
    ));
}

/// Pushes view-setting and board-size changes into the material.
fn sync_grid(
    grid: Res<GridBuffers>,
    view: Res<ViewSettings>,
    mut clear: ResMut<ClearColor>,
    mut materials: ResMut<Assets<GridMaterial>>,
    quad: Single<(&MeshMaterial2d<GridMaterial>, &mut Transform), With<GridQuad>>,
) {
    if !grid.is_changed() && !view.is_changed() {
        return;
    }
    let (material, mut transform) = quad.into_inner();
    transform.scale = grid.size.as_vec2().extend(1.0);
    clear.0 = view.theme.palette().outside;
    if let Some(mut material) = materials.get_mut(&material.0) {
        material.view = GridView::new(&view, &grid);
        if material.cells != grid.front {
            material.cells = grid.front.clone();
        }
    }
}
