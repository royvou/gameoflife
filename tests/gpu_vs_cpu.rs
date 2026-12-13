//! Runs the real compute shader (`src/shaders/life.wesl`) on the GPU through
//! raw wgpu, using the app's own frame encoder ([`gpu::encode_frame`]), and
//! checks it matches the CPU reference cell for cell (ages included in the
//! ages layout), with and without idle-region skipping, across many frames.
//!
//! If the machine has no usable GPU adapter the tests print a notice and pass.

use gameoflife::{
    LIFE_SHADER,
    cpu_ref::CpuGrid,
    gpu::{self, BindGroups, CellLayout, FrameBuffers, FrameDesc, Kernel, Kernels, Params},
    rules::Rule,
};
use wgpu::util::DeviceExt;

const LAYOUTS: [CellLayout; 2] = [CellLayout::Ages, CellLayout::Bits];
/// Layouts and, for bits, with and without temporal blocking.
const MODES: [(CellLayout, bool); 3] = [
    (CellLayout::Ages, false),
    (CellLayout::Bits, false),
    (CellLayout::Bits, true),
];
/// Skipping off, skipping with a launch per tile, skipping with indirect launch.
const SKIPS: [Skip; 3] = [Skip::Off, Skip::Direct, Skip::Indirect];
const MAX_EDITS: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Skip {
    Off,
    Direct,
    Indirect,
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    plan_layout: wgpu::BindGroupLayout,
    pipelines: Vec<wgpu::ComputePipeline>,
}

fn gpu() -> Option<Gpu> {
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok()?;
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()?;

    let entry = |binding: u32, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
    let uniform = wgpu::BufferBindingType::Uniform;
    let entries = [
        entry(0, storage(true)),
        entry(1, storage(false)),
        entry(2, uniform),
        entry(3, storage(true)),
        entry(4, storage(false)),
        entry(5, storage(true)),
        entry(6, storage(false)),
        entry(7, storage(true)),
    ];
    assert_eq!(entries.len() as u32, gpu::BINDINGS);
    let plan_entries = [
        entry(10, uniform),
        entry(11, storage(true)),
        entry(12, storage(false)),
        entry(13, storage(false)),
        entry(14, storage(false)),
        entry(15, storage(false)),
    ];
    assert_eq!(plan_entries.len(), gpu::PLAN_BINDINGS.len());
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("life"),
        entries: &entries,
    });
    let plan_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("life plan"),
        entries: &plan_entries,
    });
    let pipeline_layout = |layout: &wgpu::BindGroupLayout| {
        device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("life"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        })
    };
    let (main, plan) = (pipeline_layout(&layout), pipeline_layout(&plan_layout));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("life.wesl"),
        source: wgpu::ShaderSource::Wgsl(LIFE_SHADER.into()),
    });
    let pipelines = Kernel::ALL
        .iter()
        .map(|&k| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(k.entry_point()),
                layout: Some(if k == Kernel::Plan { &plan } else { &main }),
                module: &module,
                entry_point: Some(k.entry_point()),
                // Match Bevy: workgroup memory is NOT zero-initialised, so the
                // shader must initialise everything it reads.
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: k.constants(),
                    zero_initialize_workgroup_memory: false,
                },
                cache: None,
            })
        })
        .collect();
    Some(Gpu {
        device,
        queue,
        layout,
        plan_layout,
        pipelines,
    })
}

/// A board living on the GPU across frames, set up exactly like the app's.
struct Board<'g> {
    gpu: &'g Gpu,
    width: u32,
    height: u32,
    layout: CellLayout,
    rule: Rule,
    skip: Skip,
    /// Download the cells after every frame (off for benchmarks).
    read_cells: bool,
    temporal_blocking: bool,
    front: wgpu::Buffer,
    back: wgpu::Buffer,
    counters: wgpu::Buffer,
    flags: [wgpu::Buffer; 2],
    args: [wgpu::Buffer; 2],
    params: wgpu::Buffer,
    edits: wgpu::Buffer,
    groups: [wgpu::BindGroup; 2],
    plan_groups: [wgpu::BindGroup; 2],
}

#[derive(Default)]
struct Frame {
    convert_from: Option<CellLayout>,
    clear: bool,
    randomize: Option<u32>,
    edits: Vec<(u32, bool)>,
    mark_all: bool,
    steps: u32,
}

struct Readback {
    grid: CpuGrid,
    population: u32,
    changed_tiles: u32,
}

impl<'g> Board<'g> {
    fn new(gpu: &'g Gpu, start: &CpuGrid, layout: CellLayout, skip: Skip) -> Self {
        let d = &gpu.device;
        let (w, h) = (start.width, start.height);
        let usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        // Sized for the larger layout, like the app, so conversion works in place.
        let size = CellLayout::Ages.buffer_bytes(w, h);
        let mut contents = start.to_packed(layout);
        contents.resize((size / 4) as usize, 0);
        let front = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("front"),
            contents: bytemuck::cast_slice(&contents),
            usage,
        });
        let buffer = |label, size, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let back = buffer("back", size, usage);
        let counters = buffer("counters", 8, usage);
        let tiles = u64::from(
            LAYOUTS
                .map(|l| l.tile_count(w, h))
                .into_iter()
                .max()
                .unwrap(),
        ) * 4;
        let flags = [
            buffer("flags 0", tiles, usage),
            buffer("flags 1", tiles, usage),
        ];
        let args_usage = usage | wgpu::BufferUsages::INDIRECT;
        let args = [
            buffer("args 0", 12, args_usage),
            buffer("args 1", 12, args_usage),
        ];
        let list = buffer("tile list", u64::from(gpu::MAX_TILES) * 4, usage);
        let params = buffer(
            "params",
            size_of::<Params>() as u64,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let edits = buffer("edits", MAX_EDITS * 16, usage);
        let bind = |layout, first: u32, resources: &[&wgpu::Buffer]| {
            let entries: Vec<_> = resources
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: first + i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &entries,
            })
        };
        let (l, first) = (&gpu.layout, 0);
        let groups = [
            bind(
                l,
                first,
                &[
                    &front, &back, &params, &edits, &counters, &flags[0], &flags[1], &list,
                ],
            ),
            bind(
                l,
                first,
                &[
                    &back, &front, &params, &edits, &counters, &flags[1], &flags[0], &list,
                ],
            ),
        ];
        let (l, first) = (&gpu.plan_layout, gpu::PLAN_BINDINGS.start);
        let plan_groups = [
            bind(
                l,
                first,
                &[&params, &flags[0], &flags[1], &list, &args[0], &args[1]],
            ),
            bind(
                l,
                first,
                &[&params, &flags[1], &flags[0], &list, &args[1], &args[0]],
            ),
        ];
        let mut board = Self {
            gpu,
            width: w,
            height: h,
            layout,
            rule: Rule::CONWAY,
            skip,
            read_cells: true,
            temporal_blocking: true,
            front,
            back,
            counters,
            flags,
            args,
            params,
            edits,
            groups,
            plan_groups,
        };
        // A freshly uploaded board has to be computed everywhere once.
        board.frame(Frame {
            mark_all: true,
            ..Default::default()
        });
        board
    }

    fn frame(&mut self, f: Frame) -> Readback {
        let gpu = self.gpu;
        let packed = gpu::pack_edits(self.layout, self.width, f.edits);
        assert!(packed.len() as u64 <= MAX_EDITS);
        let desc = FrameDesc {
            width: self.width,
            height: self.height,
            layout: self.layout,
            convert_from: f.convert_from,
            clear: f.clear,
            randomize: f.randomize.is_some(),
            edit_count: packed.len() as u32,
            mark_all: f.mark_all,
            steps: f.steps,
            temporal_blocking: self.temporal_blocking,
            skip_idle: self.skip != Skip::Off,
            indirect: self.skip == Skip::Indirect,
        };
        let mut params = Params::new(self.layout, self.width, self.height, self.rule);
        params.edit_count = packed.len() as u32;
        params.seed = f.randomize.unwrap_or(0);
        params.density = (0.3 * f64::from(u32::MAX)) as u32;
        params.options = desc.options();
        gpu.queue
            .write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        if !packed.is_empty() {
            gpu.queue
                .write_buffer(&self.edits, 0, bytemuck::cast_slice(&packed));
        }

        let d = &gpu.device;
        let mut encoder = d.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let kernels = Kernels(std::array::from_fn(|i| &gpu.pipelines[i]));
        gpu::encode_frame(
            &mut encoder,
            &kernels,
            &FrameBuffers {
                front: &self.front,
                back: &self.back,
                counters: &self.counters,
                flags: [&self.flags[0], &self.flags[1]],
                args: [&self.args[0], &self.args[1]],
            },
            &BindGroups {
                step: [&self.groups[0], &self.groups[1]],
                plan: [&self.plan_groups[0], &self.plan_groups[1]],
            },
            &desc,
        );

        let read = |encoder: &mut wgpu::CommandEncoder, buf: &wgpu::Buffer| {
            let staging = d.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: buf.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            encoder.copy_buffer_to_buffer(buf, 0, &staging, 0, None);
            staging
        };
        let cells = self.read_cells.then(|| read(&mut encoder, &self.front));
        let counters = read(&mut encoder, &self.counters);
        gpu.queue.submit([encoder.finish()]);

        let download = |staging: &wgpu::Buffer| -> Vec<u32> {
            staging.map_async(wgpu::MapMode::Read, .., |r| r.expect("map failed"));
            d.poll(wgpu::PollType::wait_indefinitely())
                .expect("poll failed");
            let data =
                bytemuck::pod_collect_to_vec(&staging.get_mapped_range(..).expect("mapped range"));
            staging.unmap();
            data
        };
        let counters = download(&counters);
        Readback {
            grid: cells.map_or_else(
                || CpuGrid::new(0, 0),
                |cells| {
                    CpuGrid::from_packed(self.layout, self.width, self.height, &download(&cells))
                },
            ),
            population: counters[0],
            changed_tiles: counters[1],
        }
    }

    fn step(&mut self, steps: u32) -> Readback {
        self.frame(Frame {
            steps,
            ..Default::default()
        })
    }
}

/// Deterministic pseudo-random soup (xorshift), so failures are reproducible.
fn soup(width: u32, height: u32, seed: u32) -> CpuGrid {
    let mut grid = CpuGrid::new(width, height);
    let mut s = seed | 1;
    for y in 0..height {
        for x in 0..width {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            grid.set(x, y, s.is_multiple_of(3));
        }
    }
    grid
}

fn place(grid: &mut CpuGrid, cells: &[(u32, u32)], ox: u32, oy: u32) {
    for &(x, y) in cells {
        grid.set(ox + x, oy + y, true);
    }
}

const GLIDER: [(u32, u32); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
const BLINKER: [(u32, u32); 3] = [(0, 0), (1, 0), (2, 0)];

macro_rules! require_gpu {
    () => {
        match gpu() {
            Some(g) => g,
            None => {
                eprintln!("no GPU adapter available; skipping GPU test");
                return;
            }
        }
    };
}

/// Compares a GPU readback with the CPU reference (alive/dead only for bits).
fn check(name: &str, layout: CellLayout, run: &Readback, cpu: &CpuGrid) {
    let expected = match layout {
        CellLayout::Ages => cpu.clone(),
        CellLayout::Bits => cpu.alive_only(),
    };
    let gpu = &run.grid.cells;
    if let Some(i) = gpu.iter().zip(&expected.cells).position(|(a, b)| a != b) {
        panic!(
            "{name} ({layout:?}): first mismatch at ({}, {}): gpu {} vs cpu {}",
            i as u32 % cpu.width,
            i as u32 / cpu.width,
            gpu[i],
            expected.cells[i]
        );
    }
    assert_eq!(
        run.population as usize,
        cpu.population(),
        "{name} ({layout:?}) population"
    );
}

fn cpu_steps(grid: &mut CpuGrid, rule: Rule, steps: u32) {
    for _ in 0..steps {
        grid.step(rule);
    }
}

/// Uneven step counts per frame: exercises blocked + single dispatches, odd
/// dispatch counts (buffer and flag copies) and frames with no steps.
const FRAME_STEPS: [u32; 9] = [1, 4, 7, 0, 2, 13, 3, 8, 5];

#[test]
fn soup_matches_cpu_in_both_layouts() {
    let gpu = require_gpu!();
    // Odd sizes exercise partial words, partial workgroups and the hard border.
    // 1100 wide gives the bit layout 3 tiles across (512 cells each).
    for (w, h) in [(77, 53), (130, 17), (1100, 70)] {
        for (layout, blocking) in MODES {
            for skip in SKIPS {
                let mut cpu = soup(w, h, w ^ h);
                let mut board = Board::new(&gpu, &cpu, layout, skip);
                board.temporal_blocking = blocking;
                for (i, &steps) in FRAME_STEPS.iter().enumerate() {
                    cpu_steps(&mut cpu, Rule::CONWAY, steps);
                    let run = board.step(steps);
                    check(
                        &format!("{w}x{h} blocking={blocking} {skip:?} frame {i}"),
                        layout,
                        &run,
                        &cpu,
                    );
                }
            }
        }
    }
}

#[test]
fn other_rules_match_cpu() {
    let gpu = require_gpu!();
    for text in [
        "B36/S23",
        "B3678/S34678",
        "B2/S",
        "B3/S012345678",
        "B1357/S1357",
    ] {
        let rule: Rule = text.parse().unwrap();
        for layout in LAYOUTS {
            let mut cpu = soup(100, 64, 42);
            let mut board = Board::new(&gpu, &cpu, layout, Skip::Indirect);
            board.rule = rule;
            board.frame(Frame {
                mark_all: true,
                ..Default::default()
            });
            for steps in [5, 6, 9] {
                cpu_steps(&mut cpu, rule, steps);
                check(text, layout, &board.step(steps), &cpu);
            }
        }
    }
}

/// Sparse board: most tiles are idle. Gliders flying in all four directions
/// cross tile edges and corners (the edge-aware waking), a blinker straddles
/// a tile corner (period 2, so identical after a 4-generation block but
/// never still), and a block sits still.
#[test]
fn sparse_board_skips_idle_tiles_correctly() {
    let gpu = require_gpu!();
    let se = GLIDER;
    let nw = GLIDER.map(|(x, y)| (2 - x, 2 - y));
    let ne = GLIDER.map(|(x, y)| (x, 2 - y));
    let sw = GLIDER.map(|(x, y)| (2 - x, y));
    // Bit tiles are 512 x 16 cells here, age tiles 64 x 32: both have corners at
    // (512, 64), (1024, 64), (512, 128), (1024, 192), (512, 256).
    let (w, h) = (1100, 300);
    let mut start = CpuGrid::new(w, h);
    place(&mut start, &se, 500, 52);
    place(&mut start, &nw, 1040, 210);
    place(&mut start, &ne, 500, 270);
    place(&mut start, &sw, 1035, 60);
    place(&mut start, &BLINKER, 511, 128);
    place(&mut start, &[(0, 0), (1, 0), (0, 1), (1, 1)], 40, 100);
    for (layout, blocking) in MODES {
        for skip in [Skip::Direct, Skip::Indirect] {
            let mut cpu = start.clone();
            let mut board = Board::new(&gpu, &cpu, layout, skip);
            board.temporal_blocking = blocking;
            for round in 0..6 {
                for (i, &steps) in FRAME_STEPS.iter().enumerate() {
                    cpu_steps(&mut cpu, Rule::CONWAY, steps);
                    let run = board.step(steps);
                    let name = format!("blocking={blocking} {skip:?} round {round} frame {i}");
                    check(&name, layout, &run, &cpu);
                    // 5 moving objects, each in at most 4 tiles.
                    assert!(
                        run.changed_tiles <= 20,
                        "{name}: {} tiles changed",
                        run.changed_tiles
                    );
                }
            }
            // The gliders really did travel across the tile edges.
            assert_eq!(cpu.population(), start.population());
        }
    }
}

/// Random sparks (small chaotic clusters) right at tile corners and edges of
/// an otherwise empty board, run in lockstep in every mode. Their debris
/// spreads into neighbouring tiles from every direction, including straight
/// across a corner, so a tile that is not woken when it should be shows up as
/// a mismatch. Conway patterns spread into empty space at most half a cell
/// per generation; Seeds (B2/S) and B1/S spread a full cell per generation,
/// which is what the 4-cell edge bands and the corner flags are sized for.
#[test]
fn random_sparks_at_tile_edges() {
    let gpu = require_gpu!();
    let mut rng = 0x9E37_79B9u32;
    let mut next = move |n: u32| {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng % n
    };
    // The last two run on a board over 2048², which uses 512 x 64 bit tiles
    // (the smaller one uses 512 x 16).
    let small = (1100, 300);
    let big = (2120, 2100);
    let cases = [
        ("B3/S23", small),
        ("B2/S", small),
        ("B1/S", small),
        ("B3/S23", small),
        ("B2/S", big),
        ("B1/S", big),
    ];
    for (seed, (rule, (w, h))) in cases.into_iter().enumerate() {
        let rule: Rule = rule.parse().unwrap();
        let mut cpu = CpuGrid::new(w, h);
        // Corners and edge midpoints of 512 x 64 blocks: corners of every
        // bit and age tile size used, plus random age-tile corners.
        let mut spots = Vec::new();
        for x in [512, 1024] {
            for y in [64, 128, 192, 256] {
                spots.push((x, y));
                spots.push((x, y - 32));
                spots.push((x - 256, y));
            }
        }
        for _ in 0..16 {
            spots.push((64 * (1 + next(16)), 32 * (1 + next(8))));
        }
        if w > 2048 {
            // Next to the partial tiles at the right and bottom border.
            spots.extend([(2048, 2048), (2048, 1984), (1536, 2048)]);
        }
        for (x, y) in spots {
            // Inside one tile, 3 to 9 cells from the edge(s) near a corner, or
            // near one edge only, so the neighbouring tiles start idle and
            // have to be woken.
            let (dx, dy) = (4 + next(6), 4 + next(6));
            let ox = if next(2) == 0 { x - dx } else { x + dx - 1 };
            let oy = match next(3) {
                0 => y - 16,
                1 => y - dy,
                _ => y + dy - 1,
            };
            for _ in 0..5 {
                cpu.set(ox + next(3) - 1, oy + next(3) - 1, true);
            }
        }
        let mut boards: Vec<_> = MODES
            .into_iter()
            .flat_map(|mode| [Skip::Direct, Skip::Indirect].map(|skip| (mode, skip)))
            .map(|((layout, blocking), skip)| {
                let mut board = Board::new(&gpu, &cpu, layout, skip);
                board.rule = rule;
                board.temporal_blocking = blocking;
                board
            })
            .collect();
        for (i, steps) in [1, 1, 4, 4, 4, 1, 8, 1, 12, 3, 16, 4, 6, 20, 4, 9]
            .into_iter()
            .enumerate()
        {
            cpu_steps(&mut cpu, rule, steps);
            for board in &mut boards {
                let name = format!(
                    "{rule} seed {seed} frame {i} blocking={} {:?}",
                    board.temporal_blocking, board.skip
                );
                let layout = board.layout;
                check(&name, layout, &board.step(steps), &cpu);
            }
        }
    }
}

/// Under B1/S a single cell grows a full cell per generation, the fastest
/// anything can spread. Cells placed 2 to 8 cells from bit-tile edges and
/// corners reach the neighbouring tile in the middle of a 4-generation block,
/// which only works if changes anywhere in the 4-cell edge bands wake the
/// neighbour.
#[test]
fn light_speed_crosses_tile_edges_within_a_block() {
    let gpu = require_gpu!();
    let rule: Rule = "B1/S".parse().unwrap();
    // Bit tiles are 512 x 16 cells on the small board and 512 x 64 on the
    // big one (over 2048², with partial tiles at the right and bottom).
    for (w, h) in [(1600, 400), (2120, 2100)] {
        let th = CellLayout::Bits.tile_rows(w, h);
        // Each cell grows into a different, otherwise empty neighbouring tile.
        let cells = [
            (256, th - 6),          // down into tile (0, 1)
            (800, 2 * th + 6),      // up into tile (1, 1)
            (505, 4 * th + th / 2), // right into tile (1, 4)
            (1030, th / 2),         // left into tile (1, 0)
            (1530, 3 * th - 6),     // diagonally into tile (3, 3)
        ];
        light_speed_case(&gpu, rule, w, h, &cells);
    }
}

fn light_speed_case(gpu: &Gpu, rule: Rule, w: u32, h: u32, cells: &[(u32, u32)]) {
    for (layout, blocking) in MODES {
        for skip in [Skip::Direct, Skip::Indirect] {
            for phase in 0..4 {
                let mut cpu = CpuGrid::new(w, h);
                for &(x, y) in cells {
                    cpu.set(x, y, true);
                }
                let mut board = Board::new(gpu, &cpu, layout, skip);
                board.rule = rule;
                board.temporal_blocking = blocking;
                // Shift where the blocks start relative to the growth.
                let mut steps = vec![1; phase];
                steps.extend([4, 4, 4, 1, 8]);
                for (i, n) in steps.into_iter().enumerate() {
                    cpu_steps(&mut cpu, rule, n);
                    let name =
                        format!("{w}x{h} phase {phase} frame {i} blocking={blocking} {skip:?}");
                    check(&name, layout, &board.step(n), &cpu);
                }
            }
        }
    }
}

/// With B0 empty cells are born with no neighbours, so an empty board fills
/// at once, including the cells along the hard border, and every tile stays
/// busy. Skipping must not treat an empty tile as idle.
#[test]
fn b0_rules_fill_empty_boards() {
    let gpu = require_gpu!();
    for text in ["B0/S8", "B0123478/S01234678", "B03/S23"] {
        let rule: Rule = text.parse().unwrap();
        for (layout, blocking) in MODES {
            for skip in SKIPS {
                for (w, h) in [(77, 40), (600, 70)] {
                    let mut cpu = CpuGrid::new(w, h);
                    let mut board = Board::new(&gpu, &cpu, layout, skip);
                    board.rule = rule;
                    board.temporal_blocking = blocking;
                    for steps in [1, 1, 4, 3, 8] {
                        cpu_steps(&mut cpu, rule, steps);
                        let name = format!("{text} {w}x{h} blocking={blocking} {skip:?}");
                        check(&name, layout, &board.step(steps), &cpu);
                    }
                }
            }
        }
    }
}

#[test]
fn paint_wakes_idle_tiles() {
    let gpu = require_gpu!();
    for layout in LAYOUTS {
        for skip in [Skip::Direct, Skip::Indirect] {
            let (w, h) = (600, 64);
            let mut cpu = CpuGrid::new(w, h);
            let mut board = Board::new(&gpu, &cpu, layout, skip);
            // Let everything go idle, then draw a glider and a blinker via edits.
            assert_eq!(board.step(5).changed_tiles, 0);
            let mut edits = Vec::new();
            for &(x, y) in &GLIDER {
                edits.push(((y + 30) * w + x + 254, true));
            }
            for &(x, y) in &BLINKER {
                edits.push(((y + 3) * w + x + 590, true));
            }
            for &(i, _) in &edits {
                cpu.set(i % w, i / w, true);
            }
            let run = board.frame(Frame {
                edits,
                ..Default::default()
            });
            check("painted", layout, &run, &cpu);
            for steps in FRAME_STEPS {
                cpu_steps(&mut cpu, Rule::CONWAY, steps);
                check(
                    &format!("after paint {skip:?}"),
                    layout,
                    &board.step(steps),
                    &cpu,
                );
            }
        }
    }
}

#[test]
fn erase_and_redraw_in_one_word() {
    let gpu = require_gpu!();
    for layout in LAYOUTS {
        let mut start = CpuGrid::new(40, 4);
        for x in 0..8 {
            start.set(x, 1, true);
        }
        let mut board = Board::new(&gpu, &start, layout, Skip::Indirect);
        // Touch cells of the same word: erase one, set one twice (later wins),
        // and set one in another word — checks the per-word masks.
        let edits = vec![
            (40 + 1, false),
            (40 + 2, false),
            (40 + 2, true),
            (40 + 35, true),
        ];
        let mut expected = start.clone();
        expected.set(1, 1, false);
        expected.set(35, 1, true);
        let run = board.frame(Frame {
            edits,
            ..Default::default()
        });
        check("edits", layout, &run, &expected);
    }
}

#[test]
fn ages_saturate_like_cpu() {
    let gpu = require_gpu!();
    // Still lifes and oscillators run past the 255 age cap; with skipping on,
    // tiles of saturated still lifes then go idle.
    let mut cpu = soup(40, 24, 99);
    let mut board = Board::new(&gpu, &cpu, CellLayout::Ages, Skip::Indirect);
    for _ in 0..3 {
        cpu_steps(&mut cpu, Rule::CONWAY, 100);
        check("ages", CellLayout::Ages, &board.step(100), &cpu);
    }
    assert!(cpu.cells.contains(&255), "test should reach the age cap");
}

#[test]
fn rule_change_recomputes_idle_tiles() {
    let gpu = require_gpu!();
    for layout in LAYOUTS {
        // A block is still under Conway but not under B3/S (no survival).
        let mut cpu = CpuGrid::new(100, 40);
        place(&mut cpu, &[(0, 0), (1, 0), (0, 1), (1, 1)], 50, 20);
        let mut board = Board::new(&gpu, &cpu, layout, Skip::Indirect);
        // In the ages layout a still life keeps changing until its age saturates.
        let settle = if layout == CellLayout::Ages { 300 } else { 6 };
        assert_eq!(board.step(settle).changed_tiles, 0);
        cpu_steps(&mut cpu, Rule::CONWAY, settle);
        let rule: Rule = "B3/S".parse().unwrap();
        board.rule = rule;
        let run = board.frame(Frame {
            mark_all: true,
            steps: 1,
            ..Default::default()
        });
        cpu_steps(&mut cpu, rule, 1);
        check("rule change", layout, &run, &cpu);
        assert_eq!(run.population, 0);
    }
}

#[test]
fn layout_conversion_round_trip() {
    let gpu = require_gpu!();
    let mut cpu = soup(203, 90, 5);
    let mut board = Board::new(&gpu, &cpu, CellLayout::Ages, Skip::Indirect);
    cpu_steps(&mut cpu, Rule::CONWAY, 10);
    check("ages", CellLayout::Ages, &board.step(10), &cpu);

    board.layout = CellLayout::Bits;
    let run = board.frame(Frame {
        convert_from: Some(CellLayout::Ages),
        steps: 9,
        ..Default::default()
    });
    cpu_steps(&mut cpu, Rule::CONWAY, 9);
    check("to bits", CellLayout::Bits, &run, &cpu);

    // Back to ages: every live cell restarts at age 1.
    board.layout = CellLayout::Ages;
    cpu = cpu.alive_only();
    let run = board.frame(Frame {
        convert_from: Some(CellLayout::Bits),
        ..Default::default()
    });
    check("to ages", CellLayout::Ages, &run, &cpu);
    cpu_steps(&mut cpu, Rule::CONWAY, 7);
    check("ages again", CellLayout::Ages, &board.step(7), &cpu);
}

#[test]
fn randomize_and_clear_agree_across_layouts() {
    let gpu = require_gpu!();
    let (w, h) = (300, 77);
    let empty = CpuGrid::new(w, h);
    let mut boards = LAYOUTS.map(|layout| Board::new(&gpu, &empty, layout, Skip::Indirect));
    let runs = boards.each_mut().map(|b| {
        b.frame(Frame {
            randomize: Some(1234),
            ..Default::default()
        })
    });
    // Same seed, same cells in both layouts (all at age 1); density 0.3 within a margin.
    let mut cpu = runs[0].grid.clone();
    assert_eq!(cpu, cpu.alive_only());
    assert_eq!(runs[1].grid, cpu);
    let density = f64::from(runs[0].population) / f64::from(w * h);
    assert!((0.27..0.33).contains(&density), "density {density}");

    // Randomize marks every tile, so stepping must match the CPU.
    cpu_steps(&mut cpu, Rule::CONWAY, 11);
    for (layout, board) in LAYOUTS.iter().zip(&mut boards) {
        check("randomized", *layout, &board.step(11), &cpu);
        let run = board.frame(Frame {
            clear: true,
            steps: 3,
            ..Default::default()
        });
        assert_eq!(run.population, 0);
        assert_eq!(run.changed_tiles, 0);
    }
}

/// Throughput benchmark: `cargo test --release --test gpu_vs_cpu -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_step() {
    let gpu = require_gpu!();
    let bench =
        |name: &str, start: &CpuGrid, (layout, blocking): (CellLayout, bool), skip: Skip| {
            let mut board = Board::new(&gpu, start, layout, skip);
            board.read_cells = false;
            board.temporal_blocking = blocking;
            let side = u64::from(start.width) * u64::from(start.height);
            // 256 generations per frame, like the app at high speed.
            let frames = ((40_000_000_000u64 / side / 256) as u32).clamp(4, 200);
            board.step(256); // warm up
            let t = std::time::Instant::now();
            for _ in 0..frames {
                board.step(256);
            }
            let secs = t.elapsed().as_secs_f64();
            let gens = f64::from(frames * 256);
            let mode = format!("{layout:?}{}", if blocking { "+blocked" } else { "" });
            println!(
                "{name:>21} {mode:>13} {:>8}: {:>9.0} gen/s, {:>6.1} Gcell-updates/s",
                format!("{skip:?}"),
                gens / secs,
                gens * side as f64 / secs / 1e9
            );
        };
    for side in [512u32, 1024, 2048, 4096, 8192] {
        let start = soup(side, side, 7);
        for mode in MODES {
            for skip in [Skip::Off, Skip::Indirect] {
                bench(&format!("{side}² soup"), &start, mode, skip);
            }
        }
    }
    let side = 8192;
    let mut sparse = CpuGrid::new(side, side);
    for i in 0..20 {
        place(&mut sparse, &GLIDER, 300 + i * 397, 200 + i * 311);
    }
    for mode in MODES {
        for skip in SKIPS {
            bench("8192² 20 gliders", &sparse, mode, skip);
        }
    }
}
