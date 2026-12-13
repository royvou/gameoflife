// Fragment shader that draws the cell grid onto a quad covering the whole board.

struct GridView {
    alive_young: vec4<f32>,
    alive_old: vec4<f32>,
    dead: vec4<f32>,
    grid_line: vec4<f32>,
    size: vec2<u32>,
    // Age (in generations) at which a cell reaches the "old" colour.
    age_span: f32,
    // Bit 0: grid lines. Bit 1: colour by age. Bit 2: cells use the bit layout.
    flags: u32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(0) var<uniform> grid: GridView;
@group(constants::MATERIAL_BIND_GROUP) @binding(1) var<storage, read> cells: array<u32>;

const FLAG_GRID_LINES: u32 = 1u;
const FLAG_AGE_COLOURS: u32 = 2u;
const FLAG_BITS: u32 = 4u;

// Only the inputs we need from Bevy's 2D mesh vertex output.
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(2) uv: vec2<f32>,
}

fn cell_age(c: vec2<i32>) -> u32 {
    let size = vec2<i32>(grid.size);
    if any(c < vec2<i32>(0)) || any(c >= size) {
        return 0u;
    }
    if (grid.flags & FLAG_BITS) != 0u {
        // Bit layout: one bit per cell, 32 cells per u32; live cells show as age 1.
        let words_per_row = (grid.size.x + 31u) / 32u;
        let word = cells[u32(c.y) * words_per_row + u32(c.x) / 32u];
        return (word >> (u32(c.x) & 31u)) & 1u;
    }
    // Ages layout: one byte per cell, four cells per u32 (see life.wesl).
    let words_per_row = (grid.size.x + 3u) / 4u;
    let word = cells[u32(c.y) * words_per_row + u32(c.x) / 4u];
    return (word >> ((u32(c.x) & 3u) * 8u)) & 0xFFu;
}

fn cell_colour(age: u32) -> vec4<f32> {
    if age == 0u {
        return grid.dead;
    }
    if (grid.flags & FLAG_AGE_COLOURS) == 0u {
        return grid.alive_young;
    }
    let t = clamp(f32(age - 1u) / grid.age_span, 0.0, 1.0);
    return mix(grid.alive_young, grid.alive_old, sqrt(t));
}

@fragment
fn fragment(in: FragmentInput) -> @location(0) vec4<f32> {
    // Position in cell units; (0, 0) is the top-left corner of the board.
    let p = in.uv * vec2<f32>(grid.size);
    // How many cells one screen pixel covers.
    let footprint = fwidth(p);
    let cells_per_pixel = max(footprint.x, footprint.y);

    var colour: vec4<f32>;
    if cells_per_pixel > 1.0 {
        // Zoomed out: average a 2x2 set of samples across the pixel so the
        // board reads as density instead of flickering moiré.
        var sum = vec4<f32>(0.0);
        for (var j = 0u; j < 4u; j++) {
            let offset = (vec2<f32>(f32(j & 1u), f32(j >> 1u)) - 0.5) * 0.5 * footprint;
            sum += cell_colour(cell_age(vec2<i32>(floor(p + offset))));
        }
        colour = sum * 0.25;
    } else {
        colour = cell_colour(cell_age(vec2<i32>(floor(p))));

        if (grid.flags & FLAG_GRID_LINES) != 0u {
            // Distance to the nearest cell edge, in pixels.
            let f = fract(p);
            let edge = min(f, 1.0 - f) / footprint;
            let line = 1.0 - clamp(min(edge.x, edge.y), 0.0, 1.0);
            // Fade lines in between 6 and 16 pixels per cell.
            let fade = clamp((1.0 / cells_per_pixel - 6.0) / 10.0, 0.0, 1.0);
            colour = vec4<f32>(mix(colour.rgb, grid.grid_line.rgb, line * fade * grid.grid_line.a), 1.0);
        }
    }

    return vec4<f32>(colour.rgb, 1.0);
}
