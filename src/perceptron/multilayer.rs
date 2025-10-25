use ocl::{Buffer, Result};
use std::sync::Arc;
use crate::gpu::GPU;
use crate::perceptron::SingleLayer;

pub struct MultiLayer {
    pub layers: Vec<SingleLayer>,
    gpu: Arc<GPU>,
}

impl MultiLayer {
    pub fn new(structure: Vec<usize>, gpu: Arc<GPU>) -> Result<Self> {
        assert!(structure.len() >= 2);
        let mut layers = Vec::new();
        for i in 0..structure.len() - 1 {
            layers.push(SingleLayer::new(gpu.clone(), structure[i], structure[i + 1])?);
        }
        Ok(Self { layers, gpu })
    }

    pub fn forward(&self, input_buf: &Buffer<f32>, batch_size: usize) -> Result<Vec<Buffer<f32>>> {
        let mut layer_outputs = Vec::new();
        let mut current_buf = input_buf.clone();

        for layer in &self.layers {
            let out_len = batch_size * layer.output_size;
            let out_buf = self.gpu.buffer(out_len)?;
            layer.forward(&current_buf, &out_buf, batch_size)?;
            layer_outputs.push(out_buf.clone());
            current_buf = out_buf;
        }

        Ok(layer_outputs)
    }

    pub fn backward(
        &self,
        input_buf: &Buffer<f32>,
        outputs: &[Buffer<f32>],
        grad_output_buf: &Buffer<f32>,
        batch_size: usize,
        learning_rate: f32
    ) -> Result<()> {
        let mut current_grad_buf = grad_output_buf.clone();

        for (i, layer) in self.layers.iter().rev().enumerate() {
            let layer_input_buf = if i == self.layers.len() - 1 {
                input_buf
            } else {
                &outputs[self.layers.len() - i - 2]
            };

            let next_grad_buf = self.gpu.buffer(layer.input_size * batch_size)?;
            next_grad_buf.cmd().fill(0.0f32, None).enq()?; 

            layer.backward(
                layer_input_buf,
                &outputs[self.layers.len() - i - 1],
                &current_grad_buf,
                &next_grad_buf,
                batch_size,
                learning_rate,
            )?;

            current_grad_buf = next_grad_buf;
        }

        Ok(())
    }

    pub fn compute_loss(&self, outputs: &[Buffer<f32>], targets: &[f32]) -> Result<f32> {
        let last_output = outputs.last().unwrap();
        self.layers.last().unwrap().compute_loss(last_output, targets)
    }

    pub fn train_batch(
        &self,
        batch_inputs: &[f32],
        batch_targets: &[f32],
        batch_size: usize,
        learning_rate: f32
    ) -> Result<f32> {
        let input_buf = self.gpu.buffer(batch_inputs.len())?;
        self.gpu.write(&input_buf, batch_inputs)?;

        let layer_outputs = self.forward(&input_buf, batch_size)?;
        let last_output_buf = layer_outputs.last().unwrap();

        let mut predictions = vec![0.0f32; batch_targets.len()];
        self.gpu.read(last_output_buf, &mut predictions)?;

        let grad_values: Vec<f32> = predictions
            .iter()
            .zip(batch_targets.iter())
            .map(|(p, t)| 2.0 * (p - t) / batch_size as f32)
            .collect();

        let grad_output_buf = self.gpu.buffer(batch_targets.len())?;
        self.gpu.write(&grad_output_buf, &grad_values)?;

        self.backward(&input_buf, &layer_outputs, &grad_output_buf, batch_size, learning_rate)?;
        self.compute_loss(&layer_outputs, batch_targets)
    }

    pub fn predict(&self, input_buf: &Buffer<f32>, batch_size: usize) -> Result<Vec<f32>> {
        let layer_outputs = self.forward(input_buf, batch_size)?;
        let last_output_buf = layer_outputs.last().unwrap();
        
        let mut predictions = vec![0.0f32; batch_size];
        self.gpu.read(last_output_buf, &mut predictions)?;

        Ok(predictions)
    }

    pub fn save_weights_binary(&self, folder: &str) -> Result<()> {
        for (i, layer) in self.layers.iter().enumerate() {
            layer.save_weights_binary(&format!("{}/layer_{}.bin", folder, i))?;
        }
        Ok(())
    }

    pub fn load_weights_binary(&self, folder: &str) -> Result<()> {
        for (i, layer) in self.layers.iter().enumerate() {
            layer.load_weights_binary(&format!("{}/layer_{}.bin", folder, i))?;
        }
        Ok(())
    }
}
