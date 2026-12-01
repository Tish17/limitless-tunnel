//! Sharp, stable textures under the zoom.
//!
//! The street model's textures are plain PNGs with no mipmaps. The zoom shows
//! every block through what amounts to a long telephoto lens, so the road and
//! the facades are seen at grazing angles: one pixel covers a long strip of
//! texture along the street. Without mipmaps that strip is point-sampled and
//! the surfaces dissolve into crawling streaks, worst towards the edges of the
//! frame where they are closest. This builds the mip chain once when each
//! texture loads, and [`sampler`] turns on anisotropic filtering so the
//! grazing surfaces stay sharp instead of going blurry.

use bevy::{
    image::{ImageFilterMode, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::TextureFormat,
};

/// Highest anisotropy level GPUs support.
const ANISOTROPY: u16 = 16;

/// Sampler the glTF loader starts every texture from. With anisotropy on, the
/// loader keeps these filters and only takes the wrap modes from the file.
pub fn sampler() -> ImageSamplerDescriptor {
    ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: ANISOTROPY,
        ..ImageSamplerDescriptor::linear()
    }
}

pub struct TextureMipsPlugin;

impl Plugin for TextureMipsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, generate_mipmaps);
    }
}

fn generate_mipmaps(
    mut events: MessageReader<AssetEvent<Image>>,
    mut images: ResMut<Assets<Image>>,
) {
    for event in events.read() {
        let (AssetEvent::Added { id } | AssetEvent::LoadedWithDependencies { id }) = *event else {
            continue;
        };
        // Check first: taking the image mutably marks it as changed.
        let needs_mips = images.get(id).is_some_and(|image| {
            image.texture_descriptor.mip_level_count == 1
                && image.texture_descriptor.size.depth_or_array_layers == 1
                && image.data.is_some()
                && matches!(
                    image.texture_descriptor.format,
                    TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm
                )
        });
        if !needs_mips {
            continue;
        }
        if let Some(mut image) = images.get_mut(id) {
            add_mip_chain(&mut image);
        }
    }
}

/// Appends the full mip chain to an RGBA8 image, box-filtering each level
/// from the one above. sRGB color is averaged in linear space, so the smaller
/// levels keep the brightness of the full-size one.
fn add_mip_chain(image: &mut Image) {
    let srgb = image.texture_descriptor.format == TextureFormat::Rgba8UnormSrgb;
    let size = image.texture_descriptor.size;
    let (mut width, mut height) = (size.width as usize, size.height as usize);
    let Some(data) = image.data.as_mut() else {
        return;
    };
    if data.len() != width * height * 4 {
        return;
    }

    let to_linear: Vec<f32> = (0..=255u8)
        .map(|v| {
            let c = v as f32 / 255.0;
            if !srgb {
                c
            } else if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    let to_byte = |c: f32| -> u8 {
        let c = c.clamp(0.0, 1.0);
        let c = if !srgb {
            c
        } else if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (c * 255.0 + 0.5) as u8
    };

    let mut levels = 1;
    let mut level_start = 0;
    while width > 1 || height > 1 {
        let (next_width, next_height) = ((width / 2).max(1), (height / 2).max(1));
        let mut next = Vec::with_capacity(next_width * next_height * 4);
        for y in 0..next_height {
            for x in 0..next_width {
                // The 2x2 texels this one covers (fewer on a 1-texel-wide side).
                let xs = [(2 * x).min(width - 1), (2 * x + 1).min(width - 1)];
                let ys = [(2 * y).min(height - 1), (2 * y + 1).min(height - 1)];
                for channel in 0..4 {
                    let mut sum = 0.0;
                    for &sy in &ys {
                        for &sx in &xs {
                            let byte = data[level_start + (sy * width + sx) * 4 + channel];
                            // Alpha is always linear.
                            sum += if channel == 3 {
                                byte as f32 / 255.0
                            } else {
                                to_linear[byte as usize]
                            };
                        }
                    }
                    let average = sum / 4.0;
                    next.push(if channel == 3 {
                        (average.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    } else {
                        to_byte(average)
                    });
                }
            }
        }
        level_start = data.len();
        data.extend_from_slice(&next);
        (width, height) = (next_width, next_height);
        levels += 1;
    }
    image.texture_descriptor.mip_level_count = levels;
}
