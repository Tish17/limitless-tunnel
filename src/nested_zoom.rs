//! Nested ("Droste") zoom: an endless push down the street without the camera
//! ever moving.
//!
//! # Geometry
//!
//! One *level* is a slice of the street scene, `LEVEL_START_X..LEVEL_END_X`
//! along the road. Level `n` is that slice shrunk by `r^n` towards a fixed
//! point `F` that sits on the road's centerline, on the ground:
//!
//! ```text
//!     S(p) = F + r · (p − F)          level n = Sⁿ(level 0)
//! ```
//!
//! `F` is chosen so that the far end of level `n` lands exactly on the near
//! end of level `n + 1`, so the levels form one continuous street that
//! converges on `F` (which is also where the camera looks, i.e. the vanishing
//! point). Because `F` is on the ground and on the road centerline, the ground
//! plane and the road's centerline are shared by every level.
//!
//! # Animation
//!
//! The whole construction is scaled about `F` by `exp(k·t)`. Write that as
//! `r^(-(m + φ))` with an integer `m` and a phase `φ ∈ [0, 1)`: level `n` is
//! then drawn at scale `σ = r^(n − φ)`. When `φ` reaches 1, level `n` sits
//! exactly where level `n − 1` sat at `φ = 0`, so the phase wraps back to 0
//! and nothing on screen changes — that is the seamless level switch. Only
//! `φ` is stored and each level's transform is recomputed from scratch every
//! frame, so nothing accumulates floating-point error however long it runs.
//!
//! The camera sits at a fixed point `E` inside level 0 and looks at `F`.
//! Everything level 0 has *behind* the camera is gone from view by the time
//! the phase wraps, which is why no level is ever needed in front of level 0.

use bevy::{
    asset::RenderAssetUsages,
    camera::primitives::MeshAabb,
    math::Affine3A,
    mesh::{Indices, MeshVertexAttributeId, PrimitiveTopology, VertexAttributeValues},
    pbr::PreviousGlobalTransform,
    prelude::*,
    world_serialization::WorldInstanceReady,
};

/// Zoom speed `k` in `S(t) = S₀·exp(k·t)`, in 1/s: the scene grows by a
/// factor of `e` every `1/k` seconds. This is the single knob for how fast
/// the shot pushes in; it can also be changed at runtime through
/// [`NestedZoom::rate`]. Negative values zoom out.
pub const ZOOM_RATE: f64 = 0.06;

/// Scale ratio `r` between consecutive levels. Closer to 1 makes the size
/// change where one level hands over to the next smaller, at the cost of more
/// levels being needed to reach the vanishing point.
pub const LEVEL_SCALE: f64 = 0.8;

/// Scale factor applied to the raw glTF scene. The source model's units put
/// the street roughly 60_000 units across, so we shrink it down to a
/// human-ish scale (meters).
pub const SCENE_SCALE: f32 = 1.0 / 100.0;

/// Slice of the street used as one level, along X in raw glTF units.
///
/// Both ends are at intersections, so level `n` ends with a city block and
/// level `n + 1` starts with a cross street:
/// * `-38400` is where the first intersection's asphalt begins (the strip
///   before it, `-38600..-38400`, is a curb that runs across the whole road
///   at the model's edge and would show up as a bump at every seam);
/// * `-800` is where the corner sidewalks of the last intersection we keep
///   begin.
///
/// No ground triangle crosses `-800`, and only far-off lot tiles cross
/// `-38400`; those get clipped exactly (see [`clip_mesh_to_slab`]).
const LEVEL_START_X: f32 = -38400.0;
const LEVEL_END_X: f32 = -800.0;

/// Z of the main road's centerline (raw units). The road corridor is
/// `-8050..-6250`.
const ROAD_CENTER_Z: f32 = -7150.0;

/// Camera position along the street (raw units): in the middle of the first
/// intersection of level 0.
const CAMERA_X: f32 = -37700.0;

/// Rider's eye height above the road surface, in meters.
const CAMERA_HEIGHT: f32 = 1.7;

/// Meshes wider than this (raw units) along X that cross a level boundary
/// are clipped triangle by triangle; smaller ones are kept or dropped whole
/// depending on which side their center is (cutting a lamp post in half would
/// look worse than keeping or dropping it).
const CLIP_MIN_EXTENT: f32 = 2000.0;

/// Faces within this distance (raw units) of a cut plane count as lying in it.
const CUT_PLANE_TOLERANCE: f32 = 1.0;

/// A mesh is left out of a level when, at the largest size it reaches in that
/// level, it would cover fewer than this many pixels on a 1080p-high screen.
const LOD_MIN_PIXELS: f64 = 0.75;
const LOD_REFERENCE_HEIGHT_PX: f64 = 1080.0;

/// Upper bound on how many levels are spawned, whatever LOD says.
const MAX_LEVELS: u32 = 40;

/// Clamp for a single frame's time step, so a hitch (window drag, asset
/// stall) does not turn into a visible jump in the zoom.
const MAX_FRAME_DT: f64 = 0.1;

/// Fixed geometry of the nested zoom, in world units (meters).
#[derive(Clone, Copy, Debug)]
pub struct ZoomGeometry {
    /// Scale ratio between consecutive levels, `r`.
    pub level_scale: f64,
    /// Fixed point every level shrinks towards; also the vanishing point.
    pub focus: Vec3,
    /// Where the camera sits.
    pub eye: Vec3,
}

impl ZoomGeometry {
    pub fn new(level_scale: f64) -> Self {
        assert!(
            level_scale > 0.0 && level_scale < 1.0,
            "LEVEL_SCALE must be in (0, 1)"
        );
        let r = level_scale;
        let a = f64::from(LEVEL_START_X * SCENE_SCALE);
        let b = f64::from(LEVEL_END_X * SCENE_SCALE);
        // S(a) = b  ⇔  F + r(a − F) = b  ⇔  F = (b − r·a) / (1 − r)
        let focus_x = (b - r * a) / (1.0 - r);
        let center_z = ROAD_CENTER_Z * SCENE_SCALE;
        Self {
            level_scale,
            focus: Vec3::new(focus_x as f32, 0.0, center_z),
            eye: Vec3::new(CAMERA_X * SCENE_SCALE, CAMERA_HEIGHT, center_z),
        }
    }

    /// Distance from the camera to the vanishing point.
    pub fn depth(&self) -> f32 {
        self.eye.distance(self.focus)
    }

    pub fn camera_transform(&self) -> Transform {
        Transform::from_translation(self.eye).looking_at(self.focus, Vec3::Y)
    }

    /// Scale of the level in `slot` at the given phase: `r^(slot − φ)`.
    fn level_sigma(&self, slot: u32, phase: f64) -> f64 {
        self.level_scale.powf(f64::from(slot) - phase)
    }

    /// Similarity `p ↦ F + σ(p − F)` as a transform.
    fn similarity(&self, sigma: f64) -> Transform {
        let focus = self.focus.as_dvec3();
        Transform {
            translation: (focus * (1.0 - sigma)).as_vec3(),
            rotation: Quat::IDENTITY,
            scale: Vec3::splat(sigma as f32),
        }
    }
}

/// Zoom state. `rate` is the `k` in `S(t) = S₀·exp(k·t)`.
#[derive(Resource)]
pub struct NestedZoom {
    pub rate: f64,
    pub geometry: ZoomGeometry,
    /// Position within the current level, in `[0, 1)`.
    phase: f64,
    /// Levels are spawned once the street model has loaded; the zoom holds
    /// still until then.
    ready: bool,
}

impl NestedZoom {
    pub fn is_ready(&self) -> bool {
        self.ready
    }
}

/// One copy of the street. `slot` is its fixed depth: 0 is the level the
/// camera is in, higher is smaller and farther.
#[derive(Component)]
struct ZoomLevel {
    slot: u32,
}

/// A mesh inside a [`ZoomLevel`].
#[derive(Component)]
struct LevelPart;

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
            geometry: ZoomGeometry::new(LEVEL_SCALE),
            phase: 0.0,
            ready: false,
        })
        .add_systems(Startup, spawn_street_template)
        .add_systems(
            Update,
            (build_levels, advance_zoom)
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

/// A mesh of the street, flattened out of the glTF node hierarchy.
struct Part {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
    /// Placement within a level, in meters.
    transform: Transform,
    /// Bounding sphere within a level, in meters.
    center: Vec3,
    radius: f32,
}

/// Once the glTF instance exists: flatten it into a list of meshes, cut it to
/// one level's slice, spawn every level, and throw the instance away.
#[allow(clippy::type_complexity)]
fn build_levels(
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

    let to_meters = Affine3A::from_scale(Vec3::splat(SCENE_SCALE));
    let mut parts = Vec::with_capacity(found.len());
    let (mut clipped, mut dropped, mut worst_decompose_error) = (0, 0, 0.0_f32);
    for (mut mesh_handle, material, affine) in found {
        let mesh = meshes.get(&mesh_handle).expect("checked above");
        let Some(aabb) = world_aabb(mesh, &affine) else {
            continue;
        };
        let (min, max) = aabb;
        let crosses_boundary = (min.x < LEVEL_START_X && max.x > LEVEL_START_X)
            || (min.x < LEVEL_END_X && max.x > LEVEL_END_X);

        let (min, max) = if crosses_boundary && max.x - min.x > CLIP_MIN_EXTENT {
            match clip_mesh_to_slab(mesh, &affine, LEVEL_START_X, LEVEL_END_X) {
                Some(clipped_mesh) => {
                    let Some(bounds) = world_aabb(&clipped_mesh, &affine) else {
                        dropped += 1;
                        continue;
                    };
                    mesh_handle = meshes.add(clipped_mesh);
                    clipped += 1;
                    bounds
                }
                None => (min, max),
            }
        } else {
            let center_x = (min.x + max.x) * 0.5;
            if !(LEVEL_START_X..=LEVEL_END_X).contains(&center_x) {
                dropped += 1;
                continue;
            }
            (min, max)
        };

        let placement = to_meters * affine;
        let transform = Transform::from_matrix(Mat4::from(placement));
        worst_decompose_error = worst_decompose_error.max(
            (Mat4::from(transform.compute_affine()) - Mat4::from(placement))
                .to_cols_array()
                .iter()
                .fold(0.0_f32, |m, v| m.max(v.abs())),
        );
        parts.push(Part {
            mesh: mesh_handle,
            material,
            transform,
            center: (min + max) * 0.5 * SCENE_SCALE,
            radius: (max - min).length() * 0.5 * SCENE_SCALE,
        });
    }
    if worst_decompose_error > 1e-3 {
        warn!("street node transforms lost precision when flattened: {worst_decompose_error}");
    }

    let fov_y = match camera.single() {
        Ok(Projection::Perspective(p)) => f64::from(p.fov),
        _ => 60.0_f64.to_radians(),
    };
    let geometry = zoom.geometry;
    let min_angle = LOD_MIN_PIXELS * fov_y / LOD_REFERENCE_HEIGHT_PX;

    // Deepest slot each part is still worth drawing in. Within slot n a level
    // grows from σ = rⁿ to σ = r^(n−1), so test the larger size.
    let last_slot: Vec<Option<u32>> = parts
        .iter()
        .map(|part| {
            (0..MAX_LEVELS)
                .take_while(|&slot| {
                    let sigma = geometry.level_scale.powi(slot as i32 - 1);
                    angular_size(&geometry, part, sigma) >= min_angle
                })
                .last()
        })
        .collect();
    let level_count = last_slot
        .iter()
        .flatten()
        .map(|&s| s + 1)
        .max()
        .unwrap_or(1)
        .clamp(2, MAX_LEVELS);

    let mut spawned = 0;
    for slot in 0..level_count {
        let level = commands
            .spawn((
                Name::new(format!("Zoom level {slot}")),
                ZoomLevel { slot },
                geometry.similarity(geometry.level_sigma(slot, zoom.phase)),
                Visibility::Visible,
            ))
            .id();
        for (part, last) in parts.iter().zip(&last_slot) {
            if last.is_none_or(|last| slot > last) {
                continue;
            }
            // In level 0 the camera only moves forward through the level, so
            // anything entirely behind it never comes into view.
            if slot == 0 && part.center.x + part.radius < geometry.eye.x {
                continue;
            }
            commands.spawn((
                Mesh3d(part.mesh.clone()),
                MeshMaterial3d(part.material.clone()),
                part.transform,
                LevelPart,
                ChildOf(level),
            ));
            spawned += 1;
        }
    }

    commands.entity(template_entity).despawn();
    zoom.ready = true;
    info!(
        "nested zoom: {} meshes per level ({clipped} clipped, {dropped} outside the slice), \
         {level_count} levels, {spawned} mesh entities, vanishing point {:.0} m away",
        parts.len(),
        geometry.depth(),
    );
}

/// Angle (radians) a part's bounding sphere covers on screen when its level
/// is drawn at scale `sigma`.
fn angular_size(geometry: &ZoomGeometry, part: &Part, sigma: f64) -> f64 {
    let focus = geometry.focus.as_dvec3();
    let center = focus + sigma * (part.center.as_dvec3() - focus);
    let radius = sigma * f64::from(part.radius);
    let distance = center.distance(geometry.eye.as_dvec3());
    if distance <= radius {
        return f64::INFINITY;
    }
    2.0 * (radius / distance).asin()
}

/// Bounds of a mesh after `to_world`, from its local AABB corners.
fn world_aabb(mesh: &Mesh, to_world: &Affine3A) -> Option<(Vec3, Vec3)> {
    let aabb = mesh.compute_aabb()?;
    let (center, half) = (Vec3::from(aabb.center), Vec3::from(aabb.half_extents));
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for i in 0..8 {
        let sign = Vec3::new(
            if i & 1 == 0 { -1.0 } else { 1.0 },
            if i & 2 == 0 { -1.0 } else { 1.0 },
            if i & 4 == 0 { -1.0 } else { 1.0 },
        );
        let corner = to_world.transform_point3(center + half * sign);
        min = min.min(corner);
        max = max.max(corner);
    }
    Some((min, max))
}

/// Advances the zoom phase and places every level for this frame.
fn advance_zoom(
    time: Res<Time>,
    mut zoom: ResMut<NestedZoom>,
    mut levels: Query<(&ZoomLevel, &mut Transform)>,
    mut previous: Query<&mut PreviousGlobalTransform, With<LevelPart>>,
) {
    if !zoom.ready {
        return;
    }
    let geometry = zoom.geometry;
    let dt = time.delta_secs_f64().min(MAX_FRAME_DT);
    // dφ/dt = k / ln(1/r): one level per ln(1/r)/k seconds.
    let mut phase = zoom.phase + zoom.rate * dt / (1.0 / geometry.level_scale).ln();
    let wraps = phase.floor();
    phase -= wraps;
    zoom.phase = phase;

    for (level, mut transform) in &mut levels {
        *transform = geometry.similarity(geometry.level_sigma(level.slot, phase));
    }

    if wraps != 0.0 {
        // Every level just took over the place of its neighbor. Re-express
        // last frame's transforms the same way, so motion vectors (and with
        // them motion blur) see the same smooth motion as on any other frame.
        let remap = geometry
            .similarity(geometry.level_scale.powf(wraps))
            .compute_affine();
        for mut prev in &mut previous {
            prev.0 = remap * prev.0;
        }
    }
}

/// Cuts an indexed triangle list down to `min_x <= x <= max_x`, with `x`
/// measured after `to_world`. Triangles that cross a boundary are split, and
/// every float vertex attribute is interpolated at the new vertices.
///
/// Returns `None` if the mesh is not something this handles (not a triangle
/// list, or it has non-float attributes); the caller then keeps it whole.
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
        // curb running across the road at the model's edge); keeping them
        // would leave a strip across the road at every seam.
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
