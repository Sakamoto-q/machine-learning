use std::fs;
use image::ImageReader;
use rand::{rng, seq::SliceRandom};

pub fn z_score_normalize(input: &mut [f32], mean: f32, std: f32) {
    if std == 0.0 { input.fill(0.0); return; }
    let inv_std = 1.0 / std;
    for val in input.iter_mut() { *val = (*val - mean) * inv_std; }
}

pub fn calculate_mean_std(dataset: &[&[f32]]) -> (f32, f32) {
    let total_count: usize = dataset.iter().map(|v| v.len()).sum();
    let sum: f32 = dataset.iter().flat_map(|v| v.iter().copied()).sum();
    let mean = sum / total_count as f32;
    let variance: f32 = dataset.iter().flat_map(|v| v.iter().copied()).map(|x| (x - mean).powi(2)).sum::<f32>() / total_count as f32;
    (mean, variance.sqrt())
}

pub fn load_image(path: &str, grayscale: bool) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let img = ImageReader::open(path)?.decode()?;
    let data = if grayscale {
        img.to_luma8().into_raw().into_iter().map(|p| p as f32 / 255.0).collect()
    } else {
        img.to_rgb8().into_raw().into_iter().map(|v| v as f32 / 255.0).collect()
    };
    Ok(data)
}

pub fn load_images_from_folder(folder_path: &str, grayscale: bool) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error>> {
    let mut images: Vec<_> = fs::read_dir(folder_path)?
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| {
            let path = entry.path();
            if path.is_file() {
                if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                    let ext_lower = ext.to_ascii_lowercase();
                    if matches!(ext_lower.as_str(), "png" | "jpg" | "jpeg" | "bmp") {
                        return Some(path);
                    }
                }
            }
            None
        })
        .collect();
    
    images.shuffle(&mut rng());
    let all_images: Vec<Vec<f32>> = images
        .into_iter()
        .filter_map(|path| load_image(path.to_str().unwrap(), grayscale).ok())
        .collect();
    Ok(all_images)
}