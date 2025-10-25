use std::fs;
use std::sync::Arc;
use std::time::Instant;

use crate::gpu::opencl::GPU;
use crate::perceptron::MultiLayer;

use crate::load::{calculate_mean_std, z_score_normalize};

pub struct TrainConfig<'a> {
    pub dataset_folders: Vec<(&'a str, Vec<f32>)>,
    pub grayscale: bool,
    pub input_size: usize,
    pub hidden_layers: Vec<usize>,
    pub learning_rate: f32,
    pub batch_size: usize,
    pub epochs: usize,
    pub save_folder: &'a str,
}

pub fn train(
    config: &TrainConfig,
    train_x: Vec<Vec<f32>>,
    train_y: Vec<Vec<f32>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let kernel_src = fs::read_to_string("kernel.cl")?;
    let gpu = Arc::new(GPU::new(&kernel_src)?);

    let train_x_refs: Vec<&[f32]> = train_x.iter().map(|v| v.as_slice()).collect();
    let (mean, std) = calculate_mean_std(&train_x_refs);
    let mut normalized_x = train_x.clone();
    for img in normalized_x.iter_mut() {
        z_score_normalize(img, mean, std);
    }

    let mut layers = vec![config.input_size];
    layers.extend(&config.hidden_layers);
    layers.push(config.dataset_folders[0].1.len());
    let mlp = MultiLayer::new(layers, Arc::clone(&gpu))?;

    let train_len = normalized_x.len();
    let mut loss_history = Vec::new();

    println!("Training started ({} epochs, batch size {})", config.epochs, config.batch_size);
    println!("------------------------------------------------------------");

    for epoch in 0..config.epochs {
        let mut epoch_loss = Vec::new();

        for (i, batch_start) in (0..train_len).step_by(config.batch_size).enumerate() {
            let batch_end = (batch_start + config.batch_size).min(train_len);
            let batch_x: Vec<f32> = normalized_x[batch_start..batch_end].iter().flatten().cloned().collect();
            let batch_y: Vec<f32> = train_y[batch_start..batch_end].iter().flatten().cloned().collect();

            let batch_start_time = Instant::now();
            let batch_loss = mlp.train_batch(&batch_x, &batch_y, batch_end - batch_start, config.learning_rate)?;
            let batch_duration = batch_start_time.elapsed();

            loss_history.push(batch_loss);
            epoch_loss.push(batch_loss);

            let samples_per_sec = (batch_end - batch_start) as f32 / batch_duration.as_secs_f32();

            println!(
                "Epoch {}/{} | Batch {}/{} | Loss: {:.6} | Time: {:.3} sec | Samples/sec: {:.2}",
                epoch + 1,
                config.epochs,
                i + 1,
                (train_len + config.batch_size - 1) / config.batch_size,
                batch_loss,
                batch_duration.as_secs_f32(),
                samples_per_sec
            );
        }

        println!("------------------------------------------------------------");
    }

    fs::create_dir_all(config.save_folder)?;
    mlp.save_weights_binary(config.save_folder)?;

    Ok(())
}
