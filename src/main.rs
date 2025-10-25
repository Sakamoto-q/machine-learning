pub mod gpu;
pub mod load;
pub mod model;
pub mod perceptron;

use crate::model::{train, predict, TrainConfig};
use crate::load::{load_images_from_folder, load_image};

fn main() -> Result<(), Box<dyn std::error::Error>>{
    let cat_label = vec![1.0, 0.0];
    let dog_label = vec![0.0, 1.0];

    let config = TrainConfig {
        input_size: 128 * 128,
        hidden_layers: vec![1024, 512, 256],
        dataset_folders: vec![
            ("cats", cat_label.clone()),
            ("dogs", dog_label.clone()),
        ],
        save_folder: "./saved_weights",
        grayscale: true,
        learning_rate: 0.01,
        batch_size: 16,
        epochs: 10,
    };

    let mut train_x = Vec::new();
    let mut train_y = Vec::new();

    let dataset_paths = vec![
        ("./dataset/train/cats", &cat_label),
        ("./dataset/train/dogs", &dog_label),
    ];

    for (folder_path, label) in dataset_paths {
        let images = load_images_from_folder(folder_path, config.grayscale)?;
        for img in images {
            train_x.push(img);
            train_y.push(label.clone());
        }
    }

    let test_image_path = "./dataset/test/0.jpg";
    let input_matrix = load_image(test_image_path, true)?;

    println!("✓ Loaded {} training images", train_x.len());

    train(&config, train_x, train_y)?;

    let prediction = predict(&config, &input_matrix)?;
    println!("Predict: {:?}", prediction);

    Ok(())
}