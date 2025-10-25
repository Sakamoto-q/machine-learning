use std::path::Path;
use crate::perceptron::MultiLayer;
use crate::gpu::opencl::GPU;
use ocl::Buffer;
use std::sync::Arc;
use crate::model::{TrainConfig};

use crate::load::{calculate_mean_std, z_score_normalize};

pub fn predict(
    config: &TrainConfig,
    input_matrix: &[f32],
) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let kernel_src = std::fs::read_to_string("kernel.cl")?;
    let gpu = Arc::new(GPU::new(&kernel_src)?);

    let mut layers = vec![config.input_size];
    layers.extend(&config.hidden_layers);
    layers.push(config.dataset_folders[0].1.len());
    let mlp = MultiLayer::new(layers, Arc::clone(&gpu))?;

    let weight_file = Path::new(config.save_folder);
    if weight_file.exists() {
        mlp.load_weights_binary(config.save_folder)?;
    } else {
        return Err("Weight file not found.".into());
    }

    let (mean, std) = calculate_mean_std(&[input_matrix]);
    let mut normalized_input = input_matrix.to_vec();
    z_score_normalize(&mut normalized_input, mean, std);

    let input_buffer = Buffer::builder()
        .queue(gpu.pro_que.queue().clone())
        .len(normalized_input.len())
        .copy_host_slice(&normalized_input)
        .build()?;

    let output_buffer = Buffer::builder()
        .queue(gpu.pro_que.queue().clone())
        .len(config.dataset_folders[0].1.len())
        .copy_host_slice(&vec![0.0; config.dataset_folders[0].1.len()])
        .build()?;

    let output = mlp.predict(&input_buffer, output_buffer.len())?;
    Ok(output)
}