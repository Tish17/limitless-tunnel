//! Nested ("fractal") zoom: the picture grows out of its center forever, the
//! way a 2D zoom into a photo does, while the camera never moves.
//!
//! # Why depth stretching
//!
//! Moving the camera forward (or, equivalently, scaling the world about a
//! point far ahead) is a dolly: nearby things rush past with parallax. The
//! movie's effect is a *zoom*: every point slides straight out from the
//! center and grows, and the whole frame keeps its perspective.
//!
//! For a pinhole camera at the origin looking down +X, scaling the world
//! along the view axis only, `(x, y, z) ↦ (s·x, y, z)`, moves every point's
//! image from `(y/x, z/x)` to `(y/x, z/x) / s`: exactly a 2D zoom by `1/s`
//! about the center of the frame, with no parallax at all. Compressing the
//! scene in depth by `exp(−k·t)` is therefore an exponential zoom
//! `S(t) = S₀·exp(k·t)`.
//!
//! # Levels
//!
//! The street is cut into blocks at its intersections. A *level* is one block
//! placed so that it covers depths `[D, 2D]` in front of the camera (a ×2 ring
//! of the picture); the next level is another block covering `[2D, 4D]`, and
//! so on into the vanishing point, and outwards towards the camera in the
//! other direction. Each block is stretched or squashed in depth to fit its
//! slot; widths and heights are never touched, so the road, the sidewalks and
//! the ground run straight through every seam, and the camera stays at eye
//! height above all of them.
//!
//! Zooming slides every level towards the camera in log-depth. A level that
//! has passed the camera is dropped, and a new block is appended far away,
//! where it is a few pixels across. Level positions are recomputed from one
//! number every frame, which stays bounded, so nothing drifts however long
//! the shot runs.
//!
//! Detail is streamed per level: a mesh is spawned once its level comes
//! close enough for it to cover about a pixel, so far-off levels cost almost
//! nothing.

use std::collections::VecDeque;

use bevy::{
    asset::RenderAssetUsages,
    math::Affine3A,
    mesh::{Indices, MeshVertexAttributeId, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
    world_serialization::WorldInstanceReady,
};

/// Zoom speed `k` in `S(t) = S₀·exp(k·t)`, in 1/s: the picture grows by a
/// factor of `e` every `1/k` seconds, and by [`LEVEL_ZOOM`] (one block) every
/// `ln(LEVEL_ZOOM)/k` seconds. This is the single knob for the speed of the
/// shot; it can also be changed at runtime through [`NestedZoom::rate`].
/// Negative values zoom out.
pub const ZOOM_RATE: f64 = 1.0;

/// How much the picture grows while one block passes: each block fills a
/// `[D, LEVEL_ZOOM·D]` slice of depth.
const LEVEL_ZOOM: f64 = 2.0;

/// Scale factor applied to the raw glTF scene. The source model's units put
/// the street roughly 60_000 units across, so we shrink it down to meters.
pub const SCENE_SCALE: f32 = 1.0 / 100.0;

/// Where the main road's intersections start along X (raw glTF units). Each
/// block runs from one intersection to the next, so it opens with a cross
/// street and ends with a city block. Between them the street model's ground
/// mesh has no triangle crossing these lines; at the first one only far-off
/// lot tiles do, and those are clipped exactly (see [`clip_mesh_to_slab`]).
/// The curb strip in front of the first intersection (`-38600..-38400`) runs
/// across the whole road and is left out.
const INTERSECTIONS_X: [f32; 5] = [-38400.0, -29600.0, -15200.0, -8000.0, -800.0];

/// Z of the main road's centerline (raw units). The road corridor is
/// `-8050..-6250`.
const ROAD_CENTER_Z: f32 = -7150.0;

/// Z of the left curb line (raw units). The street model is one-sided: every
/// building stands beyond this line, on the camera's left, while the right
/// side only has a sidewalk with poles and traffic lights. Everything beyond
/// it is copied over to the right side, turned around (see [`build_blocks`]).
const FAR_SIDE_Z: f32 = -8050.0;

/// Parts deeper than this across the street (raw units) are not copied: that
/// is the ground the whole model stands on, which already covers both sides.
const MAX_COPIED_DEPTH: f32 = 6000.0;

/// Eye height above the road surface, in meters.
const CAMERA_HEIGHT: f32 = 1.7;

/// Levels whose far end is closer than this (meters) are dropped. The road
/// only enters the frame from about 3 m out, so anything nearer is gone.
const NEAR_DEPTH: f64 = 1.0;

/// No level starts farther than this (meters), whatever LOD says: past it the
/// haze has swallowed everything (see `FOG_VISIBILITY` in `main.rs`).
const MAX_DEPTH: f64 = 50_000.0;

/// Meshes wider than this (raw units) along X that cross a block boundary
/// are clipped triangle by triangle; smaller ones go to the block their
/// center is in (cutting a lamp post in half would look worse).
const CLIP_MIN_EXTENT: f32 = 2000.0;

/// Faces within this distance (raw units) of a cut plane count as lying in it.
const CUT_PLANE_TOLERANCE: f32 = 1.0;

/// A mesh is spawned once it would cover at least this many pixels on a
/// 1080p-high screen.
const LOD_MIN_PIXELS: f64 = 0.75;
const LOD_REFERENCE_HEIGHT_PX: f64 = 1080.0;

/// Clamp for a single frame's time step, so a hitch (window drag, asset
/// stall) does not turn into a visible jump in the zoom.
const MAX_FRAME_DT: f64 = 0.1;

/// Zoom state. `rate` is the `k` in `S(t) = S₀·exp(k·t)`.
#[derive(Resource)]
pub struct NestedZoom {
    pub rate: f64,
    /// Where the camera sits; it looks down +X.
    pub eye: Vec3,
    /// `ln` of the depth at which the nearest level starts.
    front_log_depth: f64,
    levels: VecDeque<ActiveLevel>,
    blocks: Vec<Block>,
    /// Levels starting farther than this (`ln` depth) have nothing big
    /// enough to see.
    far_log_depth: f64,
    ready: bool,
}

impl NestedZoom {
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    pub fn camera_transform(&self) -> Transform {
        Transform::from_translation(self.eye).looking_to(Vec3::X, Vec3::Y)
    }
}

/// One block of the street, ready to be placed as a level.
struct Block {
    /// Start of the block along X, in meters (model coordinates).
    start: f32,
    /// Depth of the block's start at which it fills exactly `[D, LEVEL_ZOOM·D]`.
    /// Placing the level at depth `e^u` scales it along X by `e^u / view_distance`.
    view_distance: f64,
    /// Log-depth span of the level: `ln(LEVEL_ZOOM)`.
    log_span: f64,
    /// Meshes, biggest-on-screen first.
    parts: Vec<Part>,
}

/// A mesh of the street, flattened out of the glTF node hierarchy.
struct Part {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    /// Placement in model space, in meters.
    transform: Transform,
    /// The part is worth drawing while its level starts closer than `e^this`.
    max_log_depth: f64,
}

/// A block currently placed in front of the camera.
struct ActiveLevel {
    entity: Entity,
    block: usize,
    /// Spawned children, in the order of the block's `parts`.
    spawned: Vec<Entity>,
}

#[derive(Component)]
struct ZoomLevel;

/// The glTF scene instance we read the street from. It is never shown.
#[derive(Component)]
struct StreetTemplate;

#[derive(Component)]
struct StreetTemplateReady;

pub struct NestedZoomPlugin;

/// Systems that build and move the levels; order after this to see the
/// current frame's placement.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct NestedZoomSystems;

impl Plugin for NestedZoomPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(NestedZoom {
            rate: ZOOM_RATE,
            eye: Vec3::new(0.0, CAMERA_HEIGHT, ROAD_CENTER_Z * SCENE_SCALE),
            front_log_depth: NEAR_DEPTH.ln(),
            levels: VecDeque::new(),
            blocks: Vec::new(),
            far_log_depth: 0.0,
            ready: false,
        })
        .add_systems(Startup, spawn_street_template)
        .add_systems(
            Update,
            (build_blocks, advance_zoom)
                .chain()
                .in_set(NestedZoomSystems),
        );
    }
}

fn spawn_street_template(mut commands: Commands, asset_server: Res<AssetServer>) {
    commands
        .spawn((
            WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("model.glb"))),
            Transform::IDENTITY,
            Visibility::Hidden,
            StreetTemplate,
        ))
        .observe(|ready: On<WorldInstanceReady>, mut commands: Commands| {
            commands.entity(ready.entity).insert(StreetTemplateReady);
        });
}

/// Once the glTF instance exists: flatten it into a list of meshes, cut it
/// into blocks, and throw the instance away.
#[allow(clippy::type_complexity)]
fn build_blocks(
    mut commands: Commands,
    template: Query<(Entity, &Children), (With<StreetTemplate>, With<StreetTemplateReady>)>,
    nodes: Query<(
        &Transform,
        Option<&Children>,
        Option<&Mesh3d>,
        Option<&MeshMaterial3d<StandardMaterial>>,
    )>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut zoom: ResMut<NestedZoom>,
    camera: Query<&Projection, With<Camera3d>>,
) {
    let Ok((template_entity, roots)) = template.single() else {
        return;
    };

    // Walk the hierarchy ourselves: GlobalTransform has not been propagated
    // yet for a freshly spawned instance.
    let mut found = Vec::new();
    let mut stack: Vec<(Entity, Affine3A)> =
        roots.iter().map(|e| (e, Affine3A::IDENTITY)).collect();
    while let Some((entity, parent)) = stack.pop() {
        let Ok((transform, children, mesh, material)) = nodes.get(entity) else {
            continue;
        };
        let affine = parent * transform.compute_affine();
        if let (Some(mesh), Some(material)) = (mesh, material) {
            found.push((mesh.0.clone(), material.0.clone(), affine));
        }
        if let Some(children) = children {
            stack.extend(children.iter().map(|c| (c, affine)));
        }
    }
    // Mesh data arrives together with the scene, but don't assume it.
    if found.iter().any(|(mesh, _, _)| meshes.get(mesh).is_none()) {
        return;
    }

    let fov_y = match camera.single() {
        Ok(Projection::Perspective(p)) => f64::from(p.fov),
        _ => 55.0_f64.to_radians(),
    };
    let min_angle = LOD_MIN_PIXELS * fov_y / LOD_REFERENCE_HEIGHT_PX;
    let to_meters = Affine3A::from_scale(Vec3::splat(SCENE_SCALE));

    let mut blocks = Vec::new();
    let (mut clipped, mut total_parts) = (0, 0);
    for bounds in INTERSECTIONS_X.windows(2) {
        let (start, end) = (bounds[0], bounds[1]);
        let start_m = f64::from(start * SCENE_SCALE);
        let length_m = f64::from((end - start) * SCENE_SCALE);
        let view_distance = length_m / (LEVEL_ZOOM - 1.0);

        // This block's meshes, with their bounds in model space (raw units).
        let mut candidates = Vec::new();
        for (mesh_handle, material, affine) in &found {
            let mesh = meshes.get(mesh_handle).expect("checked above");
            let Some((min, max)) = world_aabb(mesh, affine) else {
                continue;
            };
            let crosses = min.x < end && max.x > start && (min.x < start || max.x > end);
            let (mesh_handle, min, max) = if crosses && max.x - min.x > CLIP_MIN_EXTENT {
                let Some(clipped_mesh) = clip_mesh_to_slab(mesh, affine, start, end) else {
                    continue;
                };
                let Some((min, max)) = world_aabb(&clipped_mesh, affine) else {
                    continue;
                };
                clipped += 1;
                (meshes.add(clipped_mesh), min, max)
            } else {
                let center_x = (min.x + max.x) * 0.5;
                if !(start..end).contains(&center_x) {
                    continue;
                }
                (mesh_handle.clone(), min, max)
            };
            candidates.push((mesh_handle, material.clone(), *affine, min, max));
        }

        // The right side of the street is empty in the model, so it gets a
        // copy of the left one, turned 180° about a vertical axis on the road's
        // centerline. Turning instead of mirroring keeps signs readable, and
        // the buildings still face the road. Along the street the copy is
        // turned about the middle of the left side's built-up stretch, so it
        // stays clear of the cross street at the start of the block.
        let far_side: Vec<_> = candidates
            .iter()
            .filter(|(_, _, _, min, max)| {
                (min.z + max.z) * 0.5 < FAR_SIDE_Z && max.z - min.z < MAX_COPIED_DEPTH
            })
            .cloned()
            .collect();
        let built_up = far_side.iter().fold(
            (f32::INFINITY, f32::NEG_INFINITY),
            |(lo, hi), (_, _, _, min, max)| (lo.min(min.x), hi.max(max.x)),
        );
        if built_up.0 < built_up.1 {
            let pivot = Vec3::new((built_up.0 + built_up.1) * 0.5, 0.0, ROAD_CENTER_Z);
            let turn = Affine3A::from_translation(pivot)
                * Affine3A::from_rotation_y(std::f32::consts::PI)
                * Affine3A::from_translation(-pivot);
            for (mesh_handle, material, affine, min, max) in far_side {
                let turned_min = Vec3::new(2.0 * pivot.x - max.x, min.y, 2.0 * pivot.z - max.z);
                let turned_max = Vec3::new(2.0 * pivot.x - min.x, max.y, 2.0 * pivot.z - min.z);
                candidates.push((mesh_handle, material, turn * affine, turned_min, turned_max));
            }
        }

        let mut parts = Vec::new();
        for (mesh_handle, material, affine, min, max) in candidates {
            // Depth of the part's center when the level starts at depth 1;
            // it scales with the level's start depth, while the part's
            // width and height do not. Its size on screen comes from that
            // cross-section only: the length along the view axis is what the
            // level stretches, and it barely shows (the ground, 230 m wide
            // but 20 cm thick, is a sliver at the horizon long before it is
            // small).
            let center = ((min + max) * 0.5 * SCENE_SCALE).as_dvec3();
            let extent = (max - min) * SCENE_SCALE;
            let radius = f64::from(extent.y.max(extent.z) * 0.5);
            let relative_depth = ((center.x - start_m + view_distance) / view_distance).max(1e-3);
            // Visible while radius / (e^u · relative_depth) >= min_angle.
            let max_log_depth = (radius / (min_angle * relative_depth)).ln();

            parts.push(Part {
                mesh: mesh_handle,
                material,
                transform: Transform::from_matrix(Mat4::from(to_meters * affine)),
                max_log_depth,
            });
        }
        parts.sort_by(|a, b| b.max_log_depth.total_cmp(&a.max_log_depth));
        total_parts += parts.len();
        blocks.push(Block {
            start: start_m as f32,
            view_distance,
            log_span: LEVEL_ZOOM.ln(),
            parts,
        });
    }

    zoom.far_log_depth = blocks
        .iter()
        .flat_map(|b| b.parts.first())
        .map(|p| p.max_log_depth)
        .fold(f64::NEG_INFINITY, f64::max)
        .min(MAX_DEPTH.ln());
    zoom.blocks = blocks;
    commands.entity(template_entity).despawn();
    zoom.ready = true;
    info!(
        "nested zoom: {} blocks, {total_parts} meshes ({clipped} clipped), \
         levels reach out to {:.0} m",
        zoom.blocks.len(),
        zoom.far_log_depth.exp() * LEVEL_ZOOM,
    );
}

/// Exact bounds of a mesh after `to_world`, over the vertices its triangles
/// actually use. A clipped mesh keeps every vertex of the original and only
/// drops triangles (see [`clip_mesh_to_slab`]), so its vertex buffer still
/// spans the whole uncut mesh.
fn world_aabb(mesh: &Mesh, to_world: &Affine3A) -> Option<(Vec3, Vec3)> {
    let Ok(VertexAttributeValues::Float32x3(positions)) =
        mesh.try_attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    let mut include = |index: usize| {
        if let Some(p) = positions.get(index) {
            let p = to_world.transform_point3(Vec3::from_array(*p));
            min = min.min(p);
            max = max.max(p);
        }
    };
    match mesh.try_indices_option().ok()? {
        Some(indices) => indices.iter().for_each(&mut include),
        None => (0..positions.len()).for_each(&mut include),
    }
    (min.x <= max.x).then_some((min, max))
}

/// Advances the zoom, keeps the chain of levels covering everything from the
/// camera to the vanishing point, and places every level for this frame.
fn advance_zoom(time: Res<Time>, mut commands: Commands, mut zoom: ResMut<NestedZoom>) {
    if !zoom.ready {
        return;
    }
    let zoom = &mut *zoom;
    let dt = time.delta_secs_f64().min(MAX_FRAME_DT);
    // Compressing depth by e^(−k·dt) is a 2D zoom by e^(k·dt).
    zoom.front_log_depth -= zoom.rate * dt;

    let block_count = zoom.blocks.len();
    let near = NEAR_DEPTH.ln();

    // Levels that have passed the camera go; zooming out brings them back.
    while zoom.levels.len() > 1 {
        let span = zoom.blocks[zoom.levels[0].block].log_span;
        if zoom.front_log_depth + span >= near {
            break;
        }
        zoom.front_log_depth += span;
        let level = zoom.levels.pop_front().expect("len > 1");
        commands.entity(level.entity).despawn();
    }
    while zoom.levels.is_empty() || zoom.front_log_depth > near {
        let block = match zoom.levels.front() {
            Some(front) => (front.block + block_count - 1) % block_count,
            None => 0,
        };
        if !zoom.levels.is_empty() {
            zoom.front_log_depth -= zoom.blocks[block].log_span;
        }
        let level = spawn_level(&mut commands, block);
        zoom.levels.push_front(level);
    }

    // New blocks appear far away, where they are only a few pixels across.
    loop {
        let end = zoom.front_log_depth
            + zoom
                .levels
                .iter()
                .map(|l| zoom.blocks[l.block].log_span)
                .sum::<f64>();
        let last = zoom.levels.back().expect("at least one level");
        let last_span = zoom.blocks[last.block].log_span;
        if end < zoom.far_log_depth {
            let block = (last.block + 1) % block_count;
            let level = spawn_level(&mut commands, block);
            zoom.levels.push_back(level);
        } else if zoom.levels.len() > 1 && end - last_span > zoom.far_log_depth {
            let level = zoom.levels.pop_back().expect("len > 1");
            commands.entity(level.entity).despawn();
        } else {
            break;
        }
    }

    // Place each level and stream its detail in or out.
    let mut log_depth = zoom.front_log_depth;
    for level in &mut zoom.levels {
        let block = &zoom.blocks[level.block];
        // Model X `start` lands at depth e^u; everything behind it is
        // stretched along X by e^u / view_distance.
        let stretch = log_depth.exp() / block.view_distance;
        commands.entity(level.entity).insert(Transform {
            translation: Vec3::new(
                zoom.eye.x + (stretch * (block.view_distance - f64::from(block.start))) as f32,
                0.0,
                0.0,
            ),
            rotation: Quat::IDENTITY,
            scale: Vec3::new(stretch as f32, 1.0, 1.0),
        });

        while let Some(part) = block.parts.get(level.spawned.len()) {
            if part.max_log_depth < log_depth {
                break;
            }
            let child = commands
                .spawn((
                    Mesh3d(part.mesh.clone()),
                    MeshMaterial3d(part.material.clone()),
                    part.transform,
                    ChildOf(level.entity),
                ))
                .id();
            level.spawned.push(child);
        }
        while let Some(&child) = level.spawned.last() {
            if block.parts[level.spawned.len() - 1].max_log_depth >= log_depth {
                break;
            }
            commands.entity(child).despawn();
            level.spawned.pop();
        }
        log_depth += block.log_span;
    }
}

fn spawn_level(commands: &mut Commands, block: usize) -> ActiveLevel {
    let entity = commands
        .spawn((
            Name::new(format!("Zoom level (block {block})")),
            ZoomLevel,
            Transform::IDENTITY,
            Visibility::Visible,
        ))
        .id();
    ActiveLevel {
        entity,
        block,
        spawned: Vec::new(),
    }
}

/// Cuts an indexed triangle list down to `min_x <= x <= max_x`, with `x`
/// measured after `to_world`. Triangles that cross a boundary are split, and
/// every float vertex attribute is interpolated at the new vertices.
///
/// Returns `None` if the mesh is not something this handles (not a triangle
/// list, or it has non-float attributes).
fn clip_mesh_to_slab(mesh: &Mesh, to_world: &Affine3A, min_x: f32, max_x: f32) -> Option<Mesh> {
    if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return None;
    }
    let Ok(VertexAttributeValues::Float32x3(positions)) =
        mesh.try_attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return None;
    };
    let indices: Vec<u32> = match mesh.try_indices_option().ok()? {
        Some(indices) => indices.iter().map(|i| i as u32).collect(),
        None => (0..positions.len() as u32).collect(),
    };

    let mut buffers = ClipBuffers {
        world_x: positions
            .iter()
            .map(|p| to_world.transform_point3(Vec3::from_array(*p)).x)
            .collect(),
        attributes: Vec::new(),
    };
    for (attribute, values) in mesh.try_attributes().ok()? {
        let (width, data): (usize, Vec<f32>) = match values {
            VertexAttributeValues::Float32(v) => (1, v.clone()),
            VertexAttributeValues::Float32x2(v) => (2, v.concat()),
            VertexAttributeValues::Float32x3(v) => (3, v.concat()),
            VertexAttributeValues::Float32x4(v) => (4, v.concat()),
            _ => return None,
        };
        buffers.attributes.push((attribute.id, width, data));
    }

    let mut kept = Vec::with_capacity(indices.len());
    for triangle in indices.chunks_exact(3) {
        let polygon = buffers.clip(triangle.to_vec(), min_x, true);
        let polygon = buffers.clip(polygon, max_x, false);
        // Faces lying in a cut plane are walls of whatever was cut away (the
        // curb running across the road at the model's edge, or the sides of
        // the next block's corner sidewalks); keeping them would leave a
        // strip across the road at the seam.
        let in_cut_plane = |plane: f32| {
            polygon
                .iter()
                .all(|&v| (buffers.world_x[v as usize] - plane).abs() < CUT_PLANE_TOLERANCE)
        };
        if in_cut_plane(min_x) || in_cut_plane(max_x) {
            continue;
        }
        for i in 1..polygon.len().saturating_sub(1) {
            kept.extend([polygon[0], polygon[i], polygon[i + 1]]);
        }
    }
    if kept.is_empty() {
        return None;
    }

    let mut clipped = mesh.clone();
    for (attribute, values) in clipped.try_attributes_mut().ok()? {
        let (_, width, data) = buffers
            .attributes
            .iter()
            .find(|(id, _, _)| *id == attribute.id)?;
        *values = match width {
            1 => VertexAttributeValues::Float32(data.clone()),
            2 => VertexAttributeValues::Float32x2(
                data.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
            ),
            3 => VertexAttributeValues::Float32x3(
                data.chunks_exact(3)
                    .map(|c| {
                        let v = Vec3::new(c[0], c[1], c[2]);
                        if attribute.id == Mesh::ATTRIBUTE_NORMAL.id {
                            v.normalize_or_zero().to_array()
                        } else {
                            v.to_array()
                        }
                    })
                    .collect(),
            ),
            _ => VertexAttributeValues::Float32x4(
                data.chunks_exact(4)
                    .map(|c| [c[0], c[1], c[2], c[3]])
                    .collect(),
            ),
        };
    }
    clipped.insert_indices(Indices::U32(kept));
    clipped.final_aabb = None;
    clipped.asset_usage = RenderAssetUsages::default();
    Some(clipped)
}

/// Vertex data being extended with the new vertices clipping creates.
struct ClipBuffers {
    world_x: Vec<f32>,
    attributes: Vec<(MeshVertexAttributeId, usize, Vec<f32>)>,
}

impl ClipBuffers {
    /// Sutherland–Hodgman against the plane `x = plane`, keeping the side
    /// `x >= plane` if `keep_above`, otherwise `x <= plane`.
    fn clip(&mut self, polygon: Vec<u32>, plane: f32, keep_above: bool) -> Vec<u32> {
        let side = |x: f32| if keep_above { x - plane } else { plane - x };
        let mut out = Vec::with_capacity(polygon.len() + 1);
        for (i, &current) in polygon.iter().enumerate() {
            let next = polygon[(i + 1) % polygon.len()];
            let (d_current, d_next) = (
                side(self.world_x[current as usize]),
                side(self.world_x[next as usize]),
            );
            if d_current >= 0.0 {
                out.push(current);
            }
            if (d_current >= 0.0) != (d_next >= 0.0) {
                out.push(self.interpolate(current, next, d_current / (d_current - d_next)));
            }
        }
        out
    }

    fn interpolate(&mut self, a: u32, b: u32, t: f32) -> u32 {
        let (a, b) = (a as usize, b as usize);
        let new_index = self.world_x.len() as u32;
        self.world_x
            .push(self.world_x[a] + (self.world_x[b] - self.world_x[a]) * t);
        for (_, width, data) in &mut self.attributes {
            for c in 0..*width {
                let (va, vb) = (data[a * *width + c], data[b * *width + c]);
                data.push(va + (vb - va) * t);
            }
        }
        new_index
    }
}
