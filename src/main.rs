//! "Limitless" tunnel-vision shot: the camera holds still on the street while
//! its field of view gradually narrows (a crash zoom), with chromatic
//! aberration / vignette / lens distortion / motion blur ramping up alongside
//! it to mimic the NZT-48 effect from the movie.

use bevy::{
    camera::Hdr,
    math::cubic_splines::CubicCardinalSpline,
    post_process::{
        effect_stack::{ChromaticAberration, LensDistortion, Vignette},
        motion_blur::MotionBlur,
    },
    prelude::*,
};

/// Scale factor applied to the raw glTF scene. The source model's units put
/// the street roughly 60_000 units across, so we shrink it down to a
/// human-ish scale (meters) for the camera position/FOV values below to make sense.
const SCENE_SCALE: f32 = 1.0 / 100.0;

/// Width of the scene's mesh bounding box along X, in raw glTF units
/// (measured from accessor min/max: -38600.0..17200.0). Offsetting repeated
/// copies of the scene by exactly this width tiles them edge-to-edge along
/// the street with no gap or overlap, extending how far it runs.
const STREET_TILE_WIDTH: f32 = 55800.0;

/// How many copies of the street to place end-to-end, including the original.
const STREET_TILE_COUNT: u32 = 4;

/// How long the zoom takes to go from its starting to its ending FOV, in seconds.
const ZOOM_DURATION_SECONDS: f32 = 5.0;

/// Field of view at the start of the shot, in degrees.
const FOV_START_DEGREES: f32 = 130.0;

/// Field of view at the end of the shot, in degrees — narrower reads as "zoomed in".
const FOV_END_DEGREES: f32 = 1.0;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_systems(Startup, setup)
        .add_systems(Update, zoom_camera)
        .run();
}

/// State for the zoom animation. The camera itself doesn't move; this just
/// tracks how far into the zoom we are.
#[derive(Component, Default)]
struct ZoomState {
    elapsed: f32,
}

fn setup(mut commands: Commands, asset_server: Res<AssetServer>) {
    // Control points tracing the street, in scene-local units (pre-scale).
    // X positions come from the StreetLamp2..9 nodes baked into the glTF scene
    // graph (world-space, sorted along the street). Z sits on the road
    // centerline between the two lamp rows (z=-7900 and z=-6401), Y is a
    // rider's eye height above the road surface (~1.7m once scaled).
    //
    // StreetLamp3 (x=-18800.0) and StreetLamp7 (x=-17835.6) stand almost
    // directly across the road from each other, barely 964 units apart on X.
    // Feeding both into the Catmull-Rom spline next to neighboring points
    // 7000+ units away makes the curve overshoot and briefly reverse on X,
    // which is what flips buildings from one side of the screen to the
    // other mid-flight. Merging them into their midpoint keeps the path
    // monotonic along the street.
    let control_points = vec![
        Vec3::new(-34950.0, 170.0, -7150.0),
        Vec3::new(-31808.14, 170.0, -7150.0),
        Vec3::new(-25983.96, 170.0, -7150.0),
        Vec3::new(-18317.8, 170.0, -7150.0),
        Vec3::new(-4794.79, 170.0, -7150.0),
        Vec3::new(2913.36, 170.0, -7150.0),
        Vec3::new(5864.18, 170.0, -7150.0),
    ]
    .into_iter()
    .map(|p| p * SCENE_SCALE)
    .collect::<Vec<_>>();

    let curve = CubicCardinalSpline::new_catmull_rom(control_points)
        .to_curve()
        .expect("need at least 4 control points to build a curve");

    // Plant the camera at the start of the street, looking down it, and
    // leave it there — the shot is a static zoom, not a flythrough.
    let start = curve.position(0.0);
    let look_at = curve.position(0.2);

    commands.spawn((
        Camera3d::default(),
        Hdr,
        Transform::from_translation(start).looking_at(look_at, Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            fov: FOV_START_DEGREES.to_radians(),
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
    ));

    // Tile copies of the street end-to-end along X to extend how far it runs.
    // Each copy is offset by the scene's own width, so the far edge of one
    // copy lines up with the near edge of the next (no gap or overlap).
    for i in 0..STREET_TILE_COUNT {
        let offset_x = i as f32 * STREET_TILE_WIDTH * SCENE_SCALE;
        commands.spawn((
            WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("model.glb"))),
            Transform::from_translation(Vec3::new(offset_x, 0.0, 0.0))
                .with_scale(Vec3::splat(SCENE_SCALE)),
        ));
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
            let fov_degrees = FOV_START_DEGREES + eased * (FOV_END_DEGREES - FOV_START_DEGREES);
            perspective.fov = fov_degrees.to_radians();
        }

        chromatic.intensity = eased * 0.06;
        chromatic.max_samples = 8 + (eased * 24.0) as u32;

        vignette.intensity = eased * 0.35;

        lens.intensity = eased * 0.12;
    }
}
