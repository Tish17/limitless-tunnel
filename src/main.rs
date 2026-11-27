//! "Limitless" tunnel-vision flythrough: camera races along a spline through
//! the street scene while chromatic aberration / vignette / lens distortion /
//! motion blur ramp up to mimic the NZT-48 effect from the movie.

use bevy::{
    camera::Hdr,
    math::cubic_splines::{CubicCardinalSpline, CubicCurve},
    post_process::{
        effect_stack::{ChromaticAberration, LensDistortion, Vignette},
        motion_blur::MotionBlur,
    },
    prelude::*,
};

/// Scale factor applied to the raw glTF scene. The source model's units put
/// the street roughly 60_000 units across, so we shrink it down to a
/// human-ish scale (meters) for the camera speed/FOV values below to make sense.
const SCENE_SCALE: f32 = 1.0 / 100.0;

/// How long the initial ramp-in takes before the flythrough settles into its
/// constant cruise speed, in seconds. The movie's shot reads as a steady,
/// near-constant push forward rather than a continuously-accelerating one.
const RAMP_UP_SECONDS: f32 = 1.5;

fn main() {
    App::new()
        .add_plugins(DefaultPlugins)
        .add_systems(Startup, setup)
        .add_systems(Update, fly_camera)
        .run();
}

/// Marker + state for the entity that flies along the street.
#[derive(Component)]
struct CameraPath {
    curve: CubicCurve<Vec3>,
    /// Parametric position along the curve, in the curve's own domain (0..=segments).
    t: f32,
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

    commands.spawn((
        Camera3d::default(),
        Hdr,
        Projection::Perspective(PerspectiveProjection {
            fov: 45.0_f32.to_radians(),
            ..default()
        }),
        ChromaticAberration::default(),
        Vignette::default(),
        LensDistortion::default(),
        MotionBlur {
            shutter_angle: 0.15,
            samples: 2,
        },
        CameraPath {
            curve,
            t: 0.0,
            elapsed: 0.0,
        },
    ));

    commands.spawn((
        WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset("model.glb"))),
        Transform::from_scale(Vec3::splat(SCENE_SCALE)),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::default().looking_to(Vec3::new(-0.4, -0.8, -0.3), Vec3::Y),
    ));
}

fn fly_camera(
    time: Res<Time>,
    mut query: Query<(
        &mut Transform,
        &mut Projection,
        &mut CameraPath,
        &mut ChromaticAberration,
        &mut Vignette,
        &mut LensDistortion,
    )>,
) {
    for (mut transform, mut projection, mut path, mut chromatic, mut vignette, mut lens) in
        &mut query
    {
        path.elapsed += time.delta_secs();
        let intensity = (path.elapsed / RAMP_UP_SECONDS).clamp(0.0, 1.0);
        let eased = intensity * intensity * (3.0 - 2.0 * intensity); // smoothstep

        let max_t = path.curve.domain().end();
        // Ramp from a crawl up to a constant cruise speed, then hold it —
        // the movie's shot doesn't keep accelerating for its whole length.
        let speed = 0.05 + eased * 0.2;
        path.t = (path.t + speed * time.delta_secs()).min(max_t);

        let pos = path.curve.position(path.t);
        let look_ahead_t = (path.t + 0.05).min(max_t);
        let look_at = path.curve.position(look_ahead_t);
        transform.translation = pos;
        if (look_at - pos).length_squared() > 1e-6 {
            transform.look_at(look_at, Vec3::Y);
        }

        if let Projection::Perspective(perspective) = &mut *projection {
            perspective.fov = (45.0 + eased * 20.0).to_radians();
        }

        chromatic.intensity = eased * 0.06;
        chromatic.max_samples = 8 + (eased * 24.0) as u32;

        vignette.intensity = eased * 0.35;

        lens.intensity = eased * 0.12;
    }
}
