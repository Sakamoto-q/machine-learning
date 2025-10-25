use ocl::{Buffer, Result};
use std::sync::Arc;
use crate::gpu::GPU;
use std::fs::File;
use std::io::{Write, Read};

pub struct SingleLayer {
    gpu: Arc<GPU>,
    pub weights: Buffer<f32>,
    pub bias: Buffer<f32>,
    pub input_size: usize,
    pub output_size: usize,
}

impl SingleLayer {
    pub fn new(gpu: Arc<GPU>, input_size: usize, output_size: usize) -> Result<Self> {
        let weights = gpu.buffer(input_size * output_size)?;
        let bias = gpu.buffer(output_size)?;

        let mut w_init = vec![0.0f32; input_size * output_size];
        let std = (2.0 / input_size as f32).sqrt();
        for w in w_init.iter_mut() {
            *w = (rand::random::<f32>() * 2.0 - 1.0) * std;
        }
        gpu.write(&weights, &w_init)?;
        gpu.write(&bias, &vec![0.01f32; output_size])?;

        Ok(Self { gpu, weights, bias, input_size, output_size })
    }

    pub fn forward(&self, input_buf: &Buffer<f32>, output_buf: &Buffer<f32>, batch_size: usize) -> Result<()> {
        let kernel = self.gpu.pro_que.kernel_builder("forward_kernel")
            .arg(&self.weights)
            .arg(&self.bias)
            .arg(input_buf)
            .arg(output_buf)
            .arg(self.input_size as u32)
            .arg(self.output_size as u32)
            .arg(batch_size as u32)
            .global_work_size([self.output_size, batch_size])
            .build()?;
        unsafe { kernel.enq()?; }
        Ok(())
    }

    pub fn backward(
        &self,
        input_buf: &Buffer<f32>,
        output_buf: &Buffer<f32>,
        grad_output_buf: &Buffer<f32>,
        grad_input_buf: &Buffer<f32>,
        batch_size: usize,
        learning_rate: f32
    ) -> Result<()> {
        let kernel = self.gpu.pro_que.kernel_builder("backward_kernel")
            .arg(&self.weights)
            .arg(&self.bias)
            .arg(input_buf)
            .arg(output_buf)
            .arg(grad_output_buf)
            .arg(grad_input_buf)
            .arg(self.input_size as u32)
            .arg(self.output_size as u32)
            .arg(batch_size as u32)
            .arg(learning_rate)
            .global_work_size([self.output_size, batch_size])
            .build()?;
        unsafe { kernel.enq()?; }
        Ok(())
    }

    pub fn compute_loss(&self, predictions_buf: &Buffer<f32>, targets: &[f32]) -> Result<f32> {
        let size = targets.len();
        let targets_buf = self.gpu.buffer(size)?;
        self.gpu.write(&targets_buf, targets)?;
        let loss_buf = self.gpu.buffer(size)?;

        let kernel = self.gpu.pro_que.kernel_builder("mse_loss_kernel")
            .arg(predictions_buf)
            .arg(&targets_buf)
            .arg(&loss_buf)
            .arg(size as u32)
            .global_work_size(size)
            .build()?;
        unsafe { kernel.enq()?; }

        let mut loss_vec = vec![0.0f32; size];
        self.gpu.read(&loss_buf, &mut loss_vec)?;
        Ok(loss_vec.iter().sum::<f32>() / size as f32)
    }

    pub fn save_weights_binary(&self, path: &str) -> Result<()> {
        let mut weights_vec = vec![0.0f32; self.input_size * self.output_size];
        let mut bias_vec = vec![0.0f32; self.output_size];

        self.gpu.read(&self.weights, &mut weights_vec)?;
        self.gpu.read(&self.bias, &mut bias_vec)?;

        let mut file = File::create(path)?;
        file.write_all(bytemuck::cast_slice(&weights_vec))?;
        file.write_all(bytemuck::cast_slice(&bias_vec))?;
        Ok(())
    }

    pub fn load_weights_binary(&self, path: &str) -> Result<()> {
        let mut file = File::open(path)?;
        let mut data: Vec<f32> = vec![0.0; self.input_size * self.output_size + self.output_size];

        file.read_exact(bytemuck::cast_slice_mut(&mut data))?;

        let (weights_vec, bias_vec) = data.split_at(self.input_size * self.output_size);

        self.gpu.write(&self.weights, weights_vec)?;
        self.gpu.write(&self.bias, bias_vec)?;
        Ok(())
    }
}
