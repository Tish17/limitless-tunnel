//! "Limitless" endless-zoom shot: the camera stands still while the picture
//! of the street grows out of its center forever (see [`nested_zoom`]), with
//! a vignette ramping in to mimic the NZT-48 effect from the movie.

mod nested_zoom;
mod texture_mips;

use bevy::{
    asset::RenderAssetUsages,
    camera::Hdr,
    light::{CascadeShadowConfigBuilder, NotShadowCaster, NotShadowReceiver},
    pbr::{DistanceFog, FogFalloff},
    post_process::effect_stack::Vignette,
    prelude::*,
};
use nested_zoom::{NestedZoom, NestedZoomPlugin};
use texture_mips::TextureMipsPlugin;

/// How long the vignette takes to ramp in once the street is on screen,
/// in seconds. The zoom itself runs at a constant rate from the first frame.
const RAMP_UP_SECONDS: f32 = 1.5;

/// Vertical field of view. It stays fixed: all apparent motion comes from the
/// nested zoom, so changing the FOV would break the constant zoom speed.
const CAMERA_FOV_DEGREES: f32 = 55.0;

/// Haze the street dissolves into towards the vanishing point. The fog, the
/// sky at the horizon, and the clear color all use it, so there is no seam
/// anywhere between geometry and sky.
const HAZE_COLOR: Color = Color::srgb(0.72, 0.80, 0.88);
const SKY_ZENITH_COLOR: Color = Color::srgb(0.25, 0.50, 0.90);
const SUN_GLOW_COLOR: Color = Color::srgba(1.0, 0.86, 0.6, 0.5);

/// Distance (meters) at which the haze has all but swallowed the street. The
/// zoom keeps streets coming out of the vanishing point from tens of
/// kilometers away; by the time they are big enough to see, they have come
/// out of the haze.
const FOG_VISIBILITY: f32 = 25_000.0;

/// Ground color of the endless plane under the street. The street model's
/// own ground only covers its city block; this catches the view past its
/// edges.
const FILL_GROUND_COLOR: Color = Color::srgb(0.55, 0.55, 0.53);
/// How far below the street's ground the fill plane sits, in meters.
const FILL_GROUND_DEPTH: f32 = 0.03;

/// Has to enclose the farthest level (a few tens of kilometers away).
const SKY_RADIUS: f32 = 200_000.0;

fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins
                .set(bevy::gltf::GltfPlugin {
                    default_sampler: texture_mips::sampler(),
                    ..default()
                })
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "limitless-tunnel".into(),
                        // On the web: fill the page instead of a fixed-size canvas.
                        fit_canvas_to_parent: true,
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    // Static hosting (GitHub Pages) has no `.meta` files; don't
                    // ask for them, every miss is a 404.
                    meta_check: bevy::asset::AssetMetaCheck::Never,
                    ..default()
                }),
            NestedZoomPlugin,
            TextureMipsPlugin,
        ))
        .insert_resource(ClearColor(HAZE_COLOR))
        .add_systems(Startup, setup)
        .add_systems(Update, ramp_vignette)
        .run();
}

/// Time since the street came on screen, for ramping the vignette in.
#[derive(Component, Default)]
struct VignetteRamp {
    elapsed: f32,
}

fn setup(
    mut commands: Commands,
    zoom: Res<NestedZoom>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let eye = zoom.eye;

    commands.spawn((
        Camera3d::default(),
        Hdr,
        zoom.camera_transform(),
        Projection::Perspective(PerspectiveProjection {
            fov: CAMERA_FOV_DEGREES.to_radians(),
            far: SKY_RADIUS * 2.0,
            ..default()
        }),
        DistanceFog {
            color: HAZE_COLOR,
            directional_light_color: SUN_GLOW_COLOR,
            directional_light_exponent: 12.0,
            falloff: FogFalloff::from_visibility_squared(FOG_VISIBILITY),
        },
        Vignette::default(),
        VignetteRamp::default(),
    ));

    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        // The light shines across the street, never along it: the zoom
        // stretches the scene along the street, and with no component along
        // that axis both the shadows and the shading of the stretched blocks
        // come out exactly as on the unstretched ones.
        Transform::default().looking_to(Vec3::new(0.0, -0.8, -0.45), Vec3::Y),
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: 10.0,
            maximum_distance: 1500.0,
            ..default()
        }
        .build(),
    ));

    // Sky dome around the camera: haze at and below the horizon, blue above.
    commands.spawn((
        Mesh3d(meshes.add(sky_dome_mesh())),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::WHITE,
            unlit: true,
            fog_enabled: false,
            cull_mode: None,
            ..default()
        })),
        Transform::from_translation(eye),
        NotShadowCaster,
        NotShadowReceiver,
    ));

    // Endless ground, so nothing past the street model's edges is empty.
    commands.spawn((
        Mesh3d(
            meshes.add(
                Plane3d::default()
                    .mesh()
                    .size(SKY_RADIUS * 1.8, SKY_RADIUS * 1.8),
            ),
        ),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: FILL_GROUND_COLOR,
            perceptual_roughness: 1.0,
            ..default()
        })),
        Transform::from_xyz(eye.x, -FILL_GROUND_DEPTH, eye.z),
        NotShadowCaster,
    ));
}

fn sky_dome_mesh() -> Mesh {
    let mut mesh = Sphere::new(SKY_RADIUS).mesh().uv(64, 32);
    let horizon = HAZE_COLOR.to_linear();
    let zenith = SKY_ZENITH_COLOR.to_linear();
    let colors: Vec<[f32; 4]> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(bevy::mesh::VertexAttributeValues::Float32x3(positions)) => positions
            .iter()
            .map(|p| {
                let up = (p[1] / SKY_RADIUS).max(0.0);
                // Stay hazy close to the horizon, then open up into blue.
                let t = up.powf(0.6);
                horizon.mix(&zenith, t).to_f32_array()
            })
            .collect(),
        _ => unreachable!("sphere meshes always have Float32x3 positions"),
    };
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    mesh.asset_usage = RenderAssetUsages::RENDER_WORLD;
    mesh
}

fn ramp_vignette(
    time: Res<Time>,
    zoom: Res<NestedZoom>,
    mut query: Query<(&mut VignetteRamp, &mut Vignette)>,
) {
    if !zoom.is_ready() {
        return;
    }
    for (mut ramp, mut vignette) in &mut query {
        // Saturates instead of growing forever, so long runs stay exact.
        ramp.elapsed = (ramp.elapsed + time.delta_secs()).min(RAMP_UP_SECONDS);
        let t = ramp.elapsed / RAMP_UP_SECONDS;
        let eased = t * t * (3.0 - 2.0 * t); // smoothstep
        vignette.intensity = eased * 0.35;
    }
}
