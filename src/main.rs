//! "Limitless" tunnel-vision shot: the camera flies forever down an
//! infinitely-tiled street while its field of view gradually narrows (a
//! crash zoom), with chromatic aberration / vignette / lens distortion /
//! motion blur ramping up alongside it to mimic the NZT-48 effect from the
//! movie.
//!
//! The street geometry itself is finite (one glTF scene), so "infinite" is
//! achieved by chunk streaming: only a handful of tile copies ever exist at
//! once. As the camera's X position crosses into a new tile, the farthest
//! trailing tile is despawned and a new one is spawned ahead, keeping memory
//! and draw calls bounded no matter how long the flight runs.

use bevy::{
    camera::Hdr,
    math::ops,
    post_process::{
        effect_stack::{ChromaticAberration, LensDistortion, Vignette},
        motion_blur::MotionBlur,
    },
    prelude::*,
};
use std::collections::BTreeMap;

/// Scale factor applied to the raw glTF scene. The source model's units put
/// the street roughly 60_000 units across, so we shrink it down to a
/// human-ish scale (meters) for the camera position/FOV values below to make sense.
const SCENE_SCALE: f32 = 1.0 / 100.0;

/// Width of the scene's mesh bounding box along X, in raw glTF units
/// (measured from accessor min/max: -38600.0..17200.0), scaled down to
/// world units. Offsetting repeated copies of the scene by exactly this
/// width tiles them edge-to-edge along the street with no gap or overlap.
const STREET_TILE_WIDTH: f32 = 55800.0 * SCENE_SCALE;

/// How many tiles are kept loaded ahead of and behind the camera's current
/// tile. With the default perspective far plane (1000 units) and a tile
/// width of ~558 units, a radius of 3 (≈1674 units ahead) comfortably covers
/// the farthest visible distance even at the narrowest zoomed-in FOV, with
/// margin so a new tile is always ready before it would otherwise pop in.
const LOADED_TILE_RADIUS: i64 = 10;

/// Starting forward speed along the street (V0 in `V(t) = V0 * e^(a*t)`),
/// in world units (meters) per second.
const FLIGHT_BASE_SPEED: f32 = 2.0;

/// Exponential growth rate (a in `V(t) = V0 * e^(a*t)`), per second. Speed
/// multiplies by `e^a ≈ 1.42` every second of flight.
const FLIGHT_GROWTH_RATE: f32 = 0.35;

/// How long the post-process intensities (chromatic aberration, vignette,
/// lens distortion) take to ramp up to their peak, in seconds. FOV itself no
/// longer uses this — see `FOV_DECAY_RATE` below.
const ZOOM_DURATION_SECONDS: f32 = 5.0;

/// Field of view at t=0 (`FOVmax` in `FOV(t) = FOVmin + (FOVmax - FOVmin) * e^(-k*t)`),
/// in degrees.
///
/// Buildings in this scene are only ~32 world units tall. At a wide value
/// like 130° (a 65° half-angle), the view cone clears their rooftops by
/// ~50 world units away and keeps opening from there — the camera ends up
/// staring into empty sky over the buildings almost immediately, which is
/// what exposes Bevy's default clear color (a plain dark gray) with no sky
/// or fog to hide it. 100° keeps a dramatic wide-angle opening shot without
/// immediately looking over the rooftops.
const FOV_MAX_DEGREES: f32 = 150.0;

/// Field of view as t→∞ (`FOVmin` in the formula above), in degrees —
/// narrower reads as "zoomed in".
///
/// 1° (near-telescopic) combined with full-strength lens distortion and
/// chromatic aberration made the buildings warp and fringe so hard the shot
/// read as broken rather than intense. 40° keeps a strong "zoomed in" push
/// without the extreme end of the curve.
const FOV_MIN_DEGREES: f32 = 10.0;

/// Decay rate (`k` in `FOV(t) = FOVmin + (FOVmax - FOVmin) * e^(-k*t)`), per
/// second. Larger values reach `FOVmin` faster.
const FOV_DECAY_RATE: f32 = 0.5;

/// Z position of the road centerline (pre-scale), on the street's original
/// tile (tile index 0). Every tile repeats this same local layout, so a
/// tile's centerline in world space is always this plus its X offset.
const ROAD_CENTER_Z: f32 = -7150.0 * SCENE_SCALE;

/// Rider's eye height above the road surface, in world units.
const CAMERA_HEIGHT: f32 = 170.0 * SCENE_SCALE;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .insert_resource(LoadedTiles::default())
        .add_systems(Startup, setup)
        .add_systems(Update, (fly_camera, zoom_camera, stream_tiles))
        .run();
}

/// State for the zoom animation.
#[derive(Component, Default)]
struct ZoomState {
    elapsed: f32,
}

/// Marker for the camera that flies down the street, so `stream_tiles` can
/// find its position without needing to also match `ZoomState`.
#[derive(Component)]
struct FlightCamera;

/// Marker for a spawned copy of the street scene. Despawning this entity
/// despawns the whole tile, since the loaded glTF scene spawns as its
/// children. Which tile slot it occupies is tracked by [`LoadedTiles`]'s key,
/// not stored here.
#[derive(Component)]
struct StreetTile;

/// Tracks which tile indices currently have a spawned [`StreetTile`], keyed
/// by index, so `stream_tiles` can diff "should be loaded" against "is
/// loaded" without re-scanning every tile entity each frame.
#[derive(Resource, Default)]
struct LoadedTiles(BTreeMap<i64, Entity>);

fn setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut tiles: ResMut<LoadedTiles>,
) {
    // The camera starts at the beginning of tile 0's street and flies down
    // +X forever; `stream_tiles` keeps tiles loaded around wherever it ends
    // up. Z sits on the road centerline between the two lamp rows
    // (z=-7900 and z=-6401 pre-scale), Y is a rider's eye height above the
    // road surface.
    let start = Vec3::new(-34950.0 * SCENE_SCALE, CAMERA_HEIGHT, ROAD_CENTER_Z);

    commands.spawn((
        Camera3d::default(),
        Hdr,
        Transform::from_translation(start).looking_to(Vec3::X, Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            fov: FOV_MAX_DEGREES.to_radians(),
            ..default()
        }),
        ChromaticAberration::default(),
        Vignette::default(),
        LensDistortion::default(),
        MotionBlur {
            shutter_angle: 0.15,
            samples: 2,
        },
        ZoomState::default(),
        FlightCamera,
    ));

    for index in -LOADED_TILE_RADIUS..=LOADED_TILE_RADIUS {
        spawn_tile(&mut commands, &asset_server, &mut tiles, index);
    }

    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_to(Vec3::new(-0.4, -0.8, -0.3), Vec3::Y),
    ));
}

/// Spawns the tile at the given index (its glTF copy is offset by
/// `index * STREET_TILE_WIDTH` along X) and records it in `tiles`.
fn spawn_tile(
    commands: &mut Commands,
    asset_server: &AssetServer,
    tiles: &mut LoadedTiles,
    index: i64,
) {
    let offset_x = index as f32 * STREET_TILE_WIDTH;
    let entity = commands
        .spawn((
            WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("model.glb"))),
            Transform::from_translation(Vec3::new(offset_x, 0.0, 0.0))
                .with_scale(Vec3::splat(SCENE_SCALE)),
            StreetTile,
        ))
        .id();
    tiles.0.insert(index, entity);
}

/// Flies the camera forever down +X, with speed growing exponentially over
/// time per `V(t) = V0 * e^(a*t)` (`t` is seconds since app start, since the
/// camera starts flying immediately at startup).
fn fly_camera(time: Res<Time>, mut camera: Single<&mut Transform, With<FlightCamera>>) {
    let speed = FLIGHT_BASE_SPEED * ops::exp(FLIGHT_GROWTH_RATE * time.elapsed_secs());
    camera.translation.x += speed * time.delta_secs();
}

/// Chunk streaming: keeps exactly the tiles within [`LOADED_TILE_RADIUS`] of
/// the camera's current tile loaded, spawning new ones ahead and despawning
/// ones left behind as the camera crosses tile boundaries. This is what lets
/// the flight run forever without the loaded geometry (or draw calls) ever
/// growing — at most `2 * LOADED_TILE_RADIUS + 1` tiles exist at once.
fn stream_tiles(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    mut tiles: ResMut<LoadedTiles>,
    camera: Single<&Transform, With<FlightCamera>>,
) {
    let current_index = (camera.translation.x / STREET_TILE_WIDTH).floor() as i64;
    let wanted_min = current_index - LOADED_TILE_RADIUS;
    let wanted_max = current_index + LOADED_TILE_RADIUS;

    for index in wanted_min..=wanted_max {
        if !tiles.0.contains_key(&index) {
            spawn_tile(&mut commands, &asset_server, &mut tiles, index);
        }
    }

    let stale: Vec<i64> = tiles
        .0
        .keys()
        .copied()
        .filter(|index| *index < wanted_min || *index > wanted_max)
        .collect();
    for index in stale {
        if let Some(entity) = tiles.0.remove(&index) {
            commands.entity(entity).despawn();
        }
    }
}

fn zoom_camera(
    time: Res<Time>,
    mut query: Query<(
        &mut Projection,
        &mut ZoomState,
        &mut ChromaticAberration,
        &mut Vignette,
        &mut LensDistortion,
    )>,
) {
    for (mut projection, mut zoom, mut chromatic, mut vignette, mut lens) in &mut query {
        zoom.elapsed += time.delta_secs();
        let t = (zoom.elapsed / ZOOM_DURATION_SECONDS).clamp(0.0, 1.0);
        let eased = t * t * (3.0 - 2.0 * t); // smoothstep

        if let Projection::Perspective(perspective) = &mut *projection {
            let fov_degrees = FOV_MIN_DEGREES
                + (FOV_MAX_DEGREES - FOV_MIN_DEGREES) * ops::exp(-FOV_DECAY_RATE * zoom.elapsed);
            perspective.fov = fov_degrees.to_radians();
        }

        chromatic.intensity = eased * 0.03;
        chromatic.max_samples = 8 + (eased * 24.0) as u32;

        vignette.intensity = eased * 0.35;

        // Capped low: at the old 0.12, combined with the narrow end FOV,
        // the barrel warp bent building edges into visible curves instead
        // of reading as a subtle lens effect.
        lens.intensity = eased * 0.04;
    }
}
