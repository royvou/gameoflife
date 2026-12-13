//! GPU simulation: owns the cell buffers and runs the compute shaders.
//!
//! The main world decides *what* should happen each frame (how many
//! generations to advance, cells to edit, clear/randomize, layout changes) and
//! records it in [`SimFrame`]. The render world turns that into compute
//! dispatches with [`gpu::encode_frame`], the same code the GPU tests run.
//!
//! After every frame the current generation is always in the `front` buffer,
//! which is the one the grid material draws.

use std::{
    num::NonZeroU64,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use bevy::{
    asset::{RenderAssetUsages, embedded_asset, load_embedded_asset},
    core_pipeline::schedule::camera_driver,
    platform::collections::HashMap,
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        gpu_readback::{Readback, ReadbackComplete},
        render_asset::RenderAssets,
        render_resource::{
            binding_types::{
                storage_buffer_read_only_sized, storage_buffer_sized, uniform_buffer_sized,
            },
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderQueue},
        storage::{GpuShaderBuffer, ShaderBuffer},
    },
};

use crate::{
    gpu::{self, BindGroups, CellLayout, FrameBuffers, FrameDesc, Kernel, Kernels, Params},
    rules::Rule,
};

/// Board sizes offered in the UI. Two buffers are needed, so 8192 x 8192 uses
/// 128 MiB in the ages layout; 16 384 x 16 384 only fits in the bit layout (64 MiB).
pub const GRID_SIZES: &[u32] = &[256, 512, 1024, 2048, 4096, 8192, 16384];
pub const DEFAULT_GRID_SIZE: u32 = 1024;
/// Largest board side that the ages layout supports.
pub const MAX_AGES_SIDE: u32 = 8192;
/// Upper end of the speed setting (generations per second).
pub const MAX_SPEED: f32 = 1_000_000.0;
/// Upper end of the generations-per-frame setting.
pub const MAX_STEPS_PER_FRAME: u32 = 16_384;

const PAINT_WORKGROUP: u32 = 64;
/// One dispatch can run at most 65 535 workgroups per dimension.
const MAX_EDITS_PER_FRAME: usize = PAINT_WORKGROUP as usize * 65_535;
/// Generations allowed to queue up while shaders are still compiling. A
/// single frame's steps are never dropped (the generation counter counts them).
const MAX_PENDING_STEPS: u32 = MAX_STEPS_PER_FRAME;
/// Frame times (seconds) the adaptive step budget steers between.
const SLOW_FRAME: f32 = 1.0 / 40.0;
const FAST_FRAME: f32 = 1.0 / 55.0;

/// The largest board side a layout supports.
pub fn max_side(layout: CellLayout) -> u32 {
    match layout {
        CellLayout::Ages => MAX_AGES_SIDE,
        CellLayout::Bits => *GRID_SIZES.last().unwrap(),
    }
}

pub struct SimulationPlugin;

impl Plugin for SimulationPlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "shaders/life.wesl");

        app.init_resource::<SimSettings>()
            .init_resource::<SimStats>()
            .init_resource::<SimFrame>()
            .add_plugins(ExtractResourcePlugin::<GridBuffers>::default())
            .add_systems(PreStartup, create_grid_buffers)
            .add_systems(Startup, spawn_counter_readback)
            .add_systems(First, reset_frame)
            .add_systems(
                Update,
                (
                    initial_soup.run_if(run_once).before(SimSet::Clock),
                    apply_layout.before(SimSet::Clock),
                    advance_clock.in_set(SimSet::Clock),
                ),
            );

        let dropped = DroppedSteps::default();
        app.insert_resource(dropped.clone());
        let render_app = app.sub_app_mut(RenderApp);
        render_app
            .insert_resource(dropped)
            .init_resource::<PendingOps>()
            .add_systems(RenderStartup, init_pipelines)
            .add_systems(ExtractSchedule, extract_ops)
            .add_systems(
                Render,
                prepare_frame.in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(RenderGraph, run_simulation.before(camera_driver));
    }
}

/// Systems that queue simulation work should run before [`SimSet::Clock`]
/// only if they need to see the step count; otherwise ordering is free.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum SimSet {
    Clock,
}

// ---------------------------------------------------------------------------
// Main world
// ---------------------------------------------------------------------------

/// User-facing simulation controls.
#[derive(Resource, Debug, Clone)]
pub struct SimSettings {
    pub running: bool,
    /// Target generations per second.
    pub speed: f32,
    /// Upper bound on generations computed in one frame.
    pub max_steps_per_frame: u32,
    pub rule: Rule,
    pub random_density: f32,
    /// Requested cell layout; the board is converted when this changes.
    pub layout: CellLayout,
    /// Skip tiles whose neighbourhood did not change in the last step.
    pub skip_idle: bool,
}

impl Default for SimSettings {
    fn default() -> Self {
        Self {
            running: true,
            speed: 30.0,
            max_steps_per_frame: 8192,
            rule: Rule::CONWAY,
            random_density: 0.25,
            layout: CellLayout::Ages,
            skip_idle: true,
        }
    }
}

#[derive(Resource, Debug, Default, Clone)]
pub struct SimStats {
    pub generation: u64,
    pub population: u32,
    /// Tiles that changed in the last step (the ones computed next step,
    /// together with their neighbours).
    pub changed_tiles: u32,
    /// Smoothed generations actually advanced per second.
    pub measured_speed: f32,
    /// True when the adaptive step budget, not the speed setting, is the limit.
    pub gpu_limited: bool,
    accumulator: f32,
    /// Generations per frame the GPU can handle while keeping the UI smooth.
    budget: f32,
}

/// Work requested for the current frame. Reset at the start of every frame.
#[derive(Resource, Debug, Default, Clone)]
pub struct SimFrame {
    steps: u32,
    clear: bool,
    randomize: Option<(u32, f32)>,
    /// Convert the board from this layout to [`GridBuffers::layout`] first.
    convert_from: Option<CellLayout>,
    /// Cell index -> alive. A map so repeated edits of a cell keep the latest.
    edits: HashMap<u32, bool>,
}

impl SimFrame {
    /// Advance this many extra generations this frame (works while paused).
    pub fn step(&mut self, n: u32) {
        self.steps += n;
    }

    pub fn clear(&mut self) {
        self.clear = true;
        self.randomize = None;
        self.edits.clear();
    }

    pub fn randomize(&mut self, seed: u32, density: f32) {
        self.clear = false;
        self.randomize = Some((seed, density));
        self.edits.clear();
    }

    pub fn set_cell(&mut self, index: u32, alive: bool) {
        if self.edits.len() < MAX_EDITS_PER_FRAME {
            self.edits.insert(index, alive);
        }
    }
}

/// The GPU buffers holding the board. Recreated when the board is resized.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct GridBuffers {
    pub size: UVec2,
    /// How cells are packed in `front` / `back`.
    pub layout: CellLayout,
    /// Always holds the latest generation after a frame; this is what is drawn.
    pub front: Handle<ShaderBuffer>,
    /// Scratch buffer for ping-ponging between generations.
    pub back: Handle<ShaderBuffer>,
    /// Two `u32`s: live cells and changed tiles, read back every frame.
    pub counters: Handle<ShaderBuffer>,
    /// Per-tile "changed" flags, ping-ponged like the cells.
    pub flags: [Handle<ShaderBuffer>; 2],
}

impl GridBuffers {
    fn buffer(bytes: u64, label: &str, buffers: &mut Assets<ShaderBuffer>) -> Handle<ShaderBuffer> {
        // Never touched on the CPU; wgpu zero-initialises it.
        let mut buffer = ShaderBuffer::with_size(bytes, RenderAssetUsages::RENDER_WORLD);
        buffer.label = label.to_owned().into();
        buffers.add(buffer)
    }

    fn create(
        side: u32,
        layout: CellLayout,
        counters: Handle<ShaderBuffer>,
        buffers: &mut Assets<ShaderBuffer>,
    ) -> Self {
        let size = UVec2::splat(side);
        // Room for the largest layout this size allows, so layouts can be
        // converted in place.
        let largest = if side <= MAX_AGES_SIDE {
            CellLayout::Ages
        } else {
            CellLayout::Bits
        };
        let cells = largest.buffer_bytes(size.x, size.y);
        let tiles = [CellLayout::Ages, CellLayout::Bits]
            .map(|l| l.tile_count(size.x, size.y))
            .into_iter()
            .max()
            .unwrap_or(1);
        let tiles = u64::from(tiles) * 4;
        Self {
            size,
            layout,
            front: Self::buffer(cells, "life cells", buffers),
            back: Self::buffer(cells, "life cells", buffers),
            counters,
            flags: [
                Self::buffer(tiles, "life tile flags", buffers),
                Self::buffer(tiles, "life tile flags", buffers),
            ],
        }
    }

    /// Replaces the board with an empty one of a new size, keeping the
    /// counters. Falls back to the bit layout if the ages layout is too big.
    pub fn resize(
        &mut self,
        side: u32,
        settings: &mut SimSettings,
        buffers: &mut Assets<ShaderBuffer>,
    ) {
        if side > max_side(settings.layout) {
            settings.layout = CellLayout::Bits;
        }
        *self = Self::create(side, settings.layout, self.counters.clone(), buffers);
    }

    pub fn tile_count(&self) -> u32 {
        self.layout.tile_count(self.size.x, self.size.y)
    }

    /// Cell index for board coordinates, or `None` outside the board.
    pub fn index(&self, cell: IVec2) -> Option<u32> {
        let in_bounds = cell.x >= 0
            && cell.y >= 0
            && (cell.x as u32) < self.size.x
            && (cell.y as u32) < self.size.y;
        in_bounds.then(|| cell.y as u32 * self.size.x + cell.x as u32)
    }

    /// Live cells (x, y) in a downloaded copy of `front`.
    pub fn decode_live(size: UVec2, layout: CellLayout, bytes: &[u8]) -> Vec<(u32, u32)> {
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(bytes);
        let wpr = layout.words_per_row(size.x) as usize;
        let per_word = layout.cells_per_word();
        let bits = layout.bits_per_cell();
        let mask = (1u32 << bits) - 1;
        let mut live = Vec::new();
        for (i, &word) in words.iter().enumerate().take(wpr * size.y as usize) {
            if word == 0 {
                continue;
            }
            let (wx, y) = ((i % wpr) as u32, (i / wpr) as u32);
            for k in 0..per_word {
                let x = wx * per_word + k;
                if x < size.x && (word >> (k * bits)) & mask != 0 {
                    live.push((x, y));
                }
            }
        }
        live
    }
}

fn create_grid_buffers(
    mut commands: Commands,
    settings: Res<SimSettings>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
) {
    let mut counters = ShaderBuffer::new(vec![0u32; 2], RenderAssetUsages::RENDER_WORLD);
    counters.label = "life counters".into();
    let counters = buffers.add(counters);
    commands.insert_resource(GridBuffers::create(
        DEFAULT_GRID_SIZE,
        settings.layout,
        counters,
        &mut buffers,
    ));
}

/// Reads the counters back from the GPU every frame (asynchronously).
fn spawn_counter_readback(mut commands: Commands, grid: Res<GridBuffers>) {
    commands
        .spawn((
            Name::new("Counter readback"),
            Readback::buffer(grid.counters.clone()),
        ))
        .observe(|event: On<ReadbackComplete>, mut stats: ResMut<SimStats>| {
            let words: Vec<u32> = bytemuck::pod_collect_to_vec(&event.data);
            if let [population, changed, ..] = words[..] {
                stats.population = population;
                stats.changed_tiles = changed;
            }
        });
}

/// Start with a random soup rather than an empty board.
fn initial_soup(mut frame: ResMut<SimFrame>, settings: Res<SimSettings>) {
    frame.randomize(0x5eed, settings.random_density);
}

fn reset_frame(mut frame: ResMut<SimFrame>) {
    frame.steps = 0;
    frame.clear = false;
    frame.randomize = None;
    frame.convert_from = None;
    frame.edits.clear();
}

/// Converts the board when the layout setting changes.
fn apply_layout(
    mut settings: ResMut<SimSettings>,
    mut grid: ResMut<GridBuffers>,
    mut frame: ResMut<SimFrame>,
) {
    if settings.layout == grid.layout {
        return;
    }
    if grid.size.x > max_side(settings.layout) {
        // Not enough room on this board size; keep the current layout.
        settings.layout = grid.layout;
        return;
    }
    frame.convert_from.get_or_insert(grid.layout);
    grid.layout = settings.layout;
}

/// Turns elapsed time into whole generations to compute this frame.
fn advance_clock(
    time: Res<Time>,
    settings: Res<SimSettings>,
    mut frame: ResMut<SimFrame>,
    mut stats: ResMut<SimStats>,
    dropped: Res<DroppedSteps>,
) {
    let dt = time.delta_secs();

    // Adaptive budget: if frames get slow while we are pushing many
    // generations, compute fewer per frame; grow again while frames are fast.
    // This keeps huge boards responsive and lets small ones run flat out.
    if stats.budget == 0.0 {
        stats.budget = 16.0;
    }
    if stats.gpu_limited || dt > SLOW_FRAME {
        if dt > SLOW_FRAME {
            stats.budget *= 0.8;
        } else if dt < FAST_FRAME {
            stats.budget *= 1.15;
        }
    }
    stats.budget = stats
        .budget
        .clamp(1.0, settings.max_steps_per_frame.max(1) as f32);

    let mut auto_steps = 0;
    if settings.running {
        stats.accumulator += dt * settings.speed;
        let wanted = stats.accumulator as u32;
        auto_steps = wanted.min(stats.budget as u32);
        stats.gpu_limited = wanted > auto_steps;
        stats.accumulator -= auto_steps as f32;
        // Don't build up an ever-growing backlog when the GPU can't keep up.
        stats.accumulator = stats.accumulator.min(1.0);
    } else {
        stats.accumulator = 0.0;
        stats.gpu_limited = false;
    }
    frame.steps += auto_steps;

    let lost = dropped.0.swap(0, Ordering::Relaxed);
    stats.generation = stats.generation.saturating_sub(lost);
    if frame.clear || frame.randomize.is_some() {
        stats.generation = 0;
    }
    stats.generation += u64::from(frame.steps);

    if dt > 0.0 {
        let instant = frame.steps as f32 / dt;
        stats.measured_speed += (instant - stats.measured_speed) * (dt * 4.0).min(1.0);
    }
}

// ---------------------------------------------------------------------------
// Render world
// ---------------------------------------------------------------------------

/// Work accumulated from the main world, waiting until the GPU side is ready.
#[derive(Resource, Default)]
struct PendingOps {
    grid: Option<AssetId<ShaderBuffer>>,
    steps: u32,
    clear: bool,
    randomize: Option<(u32, f32)>,
    convert_from: Option<CellLayout>,
    edits: HashMap<u32, bool>,
    mark_all: bool,
    rule: Rule,
    skip_idle: bool,
    /// Tiles that changed in the last step, as last read back.
    changed_tiles: u32,
    /// Rule the GPU last stepped with; a change invalidates the idle flags.
    applied_rule: Option<Rule>,
}

/// Generations the render world queued but could not run (the queue was full
/// while shaders compiled, or a resize discarded it). The main world takes
/// them off the generation counter, so it shows what actually ran.
#[derive(Resource, Clone, Default)]
struct DroppedSteps(Arc<AtomicU64>);

/// Adds a frame's generations to `queued`. Returns the new queue length and
/// how many generations did not fit. The current frame's steps always fit.
fn queue_steps(queued: u32, new: u32) -> (u32, u32) {
    let total = queued.saturating_add(new);
    let kept = total.min(MAX_PENDING_STEPS.max(new));
    (kept, total - kept)
}

fn extract_ops(
    frame: Extract<Res<SimFrame>>,
    settings: Extract<Res<SimSettings>>,
    stats: Extract<Res<SimStats>>,
    grid: Extract<Res<GridBuffers>>,
    mut pending: ResMut<PendingOps>,
    dropped: Res<DroppedSteps>,
) {
    // Clearing or randomizing resets the generation counter, so steps queued
    // before it don't count as dropped.
    let resets_counter = frame.clear || frame.randomize.is_some();
    let mut lost = 0;
    // A resize invalidates anything queued for the previous board.
    if pending.grid != Some(grid.front.id()) {
        if !resets_counter {
            lost += pending.steps;
        }
        *pending = PendingOps {
            grid: Some(grid.front.id()),
            mark_all: true,
            ..default()
        };
    }
    if let Some(from) = frame.convert_from {
        pending.convert_from.get_or_insert(from);
    }
    if resets_counter {
        pending.steps = 0;
        pending.edits.clear();
        pending.clear = frame.clear;
        pending.randomize = frame.randomize;
    }
    // Within a frame edits are applied before the queued generations run.
    for (&index, &value) in frame.edits.iter() {
        if pending.edits.len() >= MAX_EDITS_PER_FRAME {
            break;
        }
        pending.edits.insert(index, value);
    }
    let (queued, overflow) = queue_steps(pending.steps, frame.steps);
    pending.steps = queued;
    lost += overflow;
    if lost > 0 {
        dropped.0.fetch_add(u64::from(lost), Ordering::Relaxed);
    }
    pending.rule = settings.rule;
    pending.skip_idle = settings.skip_idle;
    pending.changed_tiles = stats.changed_tiles;
}

#[derive(Resource)]
struct SimPipelines {
    layout: BindGroupLayoutDescriptor,
    plan_layout: BindGroupLayoutDescriptor,
    kernels: [CachedComputePipelineId; Kernel::ALL.len()],
    params: Buffer,
    edits: Buffer,
    edits_capacity: u64,
    /// Active tiles listed by the `plan` kernel ([`gpu::MAX_TILES`] entries).
    tile_list: Buffer,
    /// Indirect dispatch arguments, alternating per step.
    args: [Buffer; 2],
}

fn edits_buffer(device: &RenderDevice, capacity: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("life edits"),
        size: capacity * 16,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn init_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
) {
    // See `gpu::BINDINGS`.
    let layout = BindGroupLayoutDescriptor::new(
        "life",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                uniform_buffer_sized(false, NonZeroU64::new(size_of::<Params>() as u64)),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, NonZeroU64::new(8)),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );
    // See `gpu::PLAN_BINDINGS`.
    let plan_layout = BindGroupLayoutDescriptor::new(
        "life plan",
        &BindGroupLayoutEntries::with_indices(
            ShaderStages::COMPUTE,
            (
                (
                    10,
                    uniform_buffer_sized(false, NonZeroU64::new(size_of::<Params>() as u64)),
                ),
                (11, storage_buffer_read_only_sized(false, None)),
                (12, storage_buffer_sized(false, None)),
                (13, storage_buffer_sized(false, None)),
                (14, storage_buffer_sized(false, NonZeroU64::new(12))),
                (15, storage_buffer_sized(false, NonZeroU64::new(12))),
            ),
        ),
    );
    let shader: Handle<Shader> = load_embedded_asset!(asset_server.as_ref(), "shaders/life.wesl");
    let kernels = Kernel::ALL.map(|kernel| {
        let layout = if kernel == Kernel::Plan {
            &plan_layout
        } else {
            &layout
        };
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("life {}", kernel.entry_point()).into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            entry_point: Some(kernel.entry_point().into()),
            constants: kernel
                .constants()
                .iter()
                .map(|&(name, value)| (name.into(), value))
                .collect(),
            ..default()
        })
    });
    let buffer = |label: &'static str, size: u64, usage: BufferUsages| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let args_usage = BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST;
    commands.insert_resource(SimPipelines {
        layout,
        plan_layout,
        kernels,
        params: buffer(
            "life params",
            size_of::<Params>() as u64,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        ),
        edits: edits_buffer(&device, 1024),
        edits_capacity: 1024,
        tile_list: buffer(
            "life tile list",
            u64::from(gpu::MAX_TILES) * 4,
            BufferUsages::STORAGE,
        ),
        args: [
            buffer("life dispatch args", 12, args_usage),
            buffer("life dispatch args", 12, args_usage),
        ],
    });
}

/// Everything [`run_simulation`] needs for this frame.
#[derive(Resource)]
struct FrameOps {
    desc: FrameDesc,
    front: Buffer,
    back: Buffer,
    counters: Buffer,
    flags: [Buffer; 2],
    args: [Buffer; 2],
    /// See [`gpu::BindGroups`].
    step_groups: [BindGroup; 2],
    plan_groups: [BindGroup; 2],
}

#[allow(clippy::too_many_arguments)]
fn prepare_frame(
    mut commands: Commands,
    mut pipelines: ResMut<SimPipelines>,
    mut pending: ResMut<PendingOps>,
    pipeline_cache: Res<PipelineCache>,
    gpu_buffers: Res<RenderAssets<GpuShaderBuffer>>,
    grid: Option<Res<GridBuffers>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    commands.remove_resource::<FrameOps>();

    let ready = pipelines
        .kernels
        .iter()
        .all(|&id| pipeline_cache.get_compute_pipeline(id).is_some());
    let Some(grid) = grid else { return };
    let get = |h: &Handle<ShaderBuffer>| gpu_buffers.get(h).map(|b| b.buffer.clone());
    let (Some(front), Some(back), Some(counters), Some(flags0), Some(flags1)) = (
        get(&grid.front),
        get(&grid.back),
        get(&grid.counters),
        get(&grid.flags[0]),
        get(&grid.flags[1]),
    ) else {
        return;
    };
    if !ready || pending.grid != Some(grid.front.id()) {
        return;
    }
    if pending.applied_rule.is_some_and(|r| r != pending.rule) {
        pending.mark_all = true;
    }
    // Nothing to do (typically: paused and untouched). Skip all GPU work,
    // including the counters, which can't have changed.
    let idle = pending.steps == 0
        && pending.edits.is_empty()
        && !pending.clear
        && pending.randomize.is_none()
        && pending.convert_from.is_none()
        && !pending.mark_all;
    if idle {
        return;
    }

    // Upload edits (merged per word), growing the edit buffer when needed.
    let edits = gpu::pack_edits(grid.layout, grid.size.x, pending.edits.drain());
    if edits.len() as u64 > pipelines.edits_capacity {
        let capacity = (edits.len() as u64).next_power_of_two();
        pipelines.edits = edits_buffer(&device, capacity);
        pipelines.edits_capacity = capacity;
    }
    if !edits.is_empty() {
        queue.write_buffer(&pipelines.edits, 0, bytemuck::cast_slice(&edits));
    }

    let changed_tiles = pending.skip_idle.then_some(pending.changed_tiles);
    let desc = FrameDesc {
        width: grid.size.x,
        height: grid.size.y,
        layout: grid.layout,
        convert_from: pending.convert_from.take(),
        clear: std::mem::take(&mut pending.clear),
        randomize: pending.randomize.is_some(),
        edit_count: edits.len() as u32,
        mark_all: std::mem::take(&mut pending.mark_all),
        steps: std::mem::take(&mut pending.steps),
        temporal_blocking: gpu::prefer_temporal_blocking(grid.size.x, grid.size.y, changed_tiles),
        skip_idle: pending.skip_idle,
        indirect: gpu::prefer_indirect(grid.layout, grid.size.x, grid.size.y, changed_tiles),
    };

    let (seed, density) = pending.randomize.take().unwrap_or((0, 0.0));
    let mut params = Params::new(grid.layout, grid.size.x, grid.size.y, pending.rule);
    params.edit_count = desc.edit_count;
    params.seed = seed;
    params.density = (f64::from(density.clamp(0.0, 1.0)) * f64::from(u32::MAX)) as u32;
    params.options = desc.options();
    queue.write_buffer(&pipelines.params, 0, bytemuck::bytes_of(&params));

    let layout = pipeline_cache.get_bind_group_layout(&pipelines.layout);
    let step_group = |src: &Buffer, dst: &Buffer, flags_in: &Buffer, flags_out: &Buffer| {
        device.create_bind_group(
            "life bind group",
            &layout,
            &BindGroupEntries::sequential((
                src.as_entire_buffer_binding(),
                dst.as_entire_buffer_binding(),
                pipelines.params.as_entire_buffer_binding(),
                pipelines.edits.as_entire_buffer_binding(),
                counters.as_entire_buffer_binding(),
                flags_in.as_entire_buffer_binding(),
                flags_out.as_entire_buffer_binding(),
                pipelines.tile_list.as_entire_buffer_binding(),
            )),
        )
    };
    let plan_layout = pipeline_cache.get_bind_group_layout(&pipelines.plan_layout);
    let args = &pipelines.args;
    let plan_group = |flags_in: &Buffer, flags_out: &Buffer, p: usize| {
        device.create_bind_group(
            "life plan bind group",
            &plan_layout,
            &BindGroupEntries::with_indices((
                (10, pipelines.params.as_entire_buffer_binding()),
                (11, flags_in.as_entire_buffer_binding()),
                (12, flags_out.as_entire_buffer_binding()),
                (13, pipelines.tile_list.as_entire_buffer_binding()),
                (14, args[p].as_entire_buffer_binding()),
                (15, args[1 - p].as_entire_buffer_binding()),
            )),
        )
    };

    pending.applied_rule = Some(pending.rule);
    commands.insert_resource(FrameOps {
        desc,
        step_groups: [
            step_group(&front, &back, &flags0, &flags1),
            step_group(&back, &front, &flags1, &flags0),
        ],
        plan_groups: [
            plan_group(&flags0, &flags1, 0),
            plan_group(&flags1, &flags0, 1),
        ],
        front,
        back,
        counters,
        flags: [flags0, flags1],
        args: args.clone(),
    });
}

fn run_simulation(
    mut render_context: RenderContext,
    ops: Option<Res<FrameOps>>,
    pipelines: Res<SimPipelines>,
    pipeline_cache: Res<PipelineCache>,
) {
    let Some(ops) = ops else { return };
    let mut compiled = Vec::with_capacity(Kernel::ALL.len());
    for &id in &pipelines.kernels {
        let Some(pipeline) = pipeline_cache.get_compute_pipeline(id) else {
            return;
        };
        compiled.push(&**pipeline);
    }
    let kernels = Kernels(std::array::from_fn(|i| compiled[i]));
    gpu::encode_frame(
        render_context.command_encoder(),
        &kernels,
        &FrameBuffers {
            front: &ops.front,
            back: &ops.back,
            counters: &ops.counters,
            flags: [&ops.flags[0], &ops.flags[1]],
            args: [&ops.args[0], &ops.args[1]],
        },
        &BindGroups {
            step: [&ops.step_groups[0], &ops.step_groups[1]],
            plan: [&ops.plan_groups[0], &ops.plan_groups[1]],
        },
        &ops.desc,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_reports_dropped_steps() {
        // While the GPU side isn't ready the queue fills up; what doesn't fit
        // is reported so the generation counter can be corrected.
        assert_eq!(queue_steps(0, 10_000), (10_000, 0));
        assert_eq!(queue_steps(10_000, 10_000), (MAX_PENDING_STEPS, 3_616));
        assert_eq!(queue_steps(MAX_PENDING_STEPS, 5), (MAX_PENDING_STEPS, 5));
        // A single frame's steps are never dropped, even above the cap.
        assert_eq!(
            queue_steps(0, MAX_PENDING_STEPS + 1),
            (MAX_PENDING_STEPS + 1, 0)
        );
        assert_eq!(queue_steps(u32::MAX, 1).1, u32::MAX - MAX_PENDING_STEPS);
    }
}
