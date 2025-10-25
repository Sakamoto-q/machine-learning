use ocl::{ProQue, Buffer};
use std::sync::Arc;

#[derive(Clone)]
pub struct GPU {
    pub pro_que: Arc<ProQue>,
}

impl GPU {
    pub fn new(kernel_src: &str) -> ocl::Result<Self> {
        let pro_que = ProQue::builder()
            .src(kernel_src)
            .dims(1)
            .build()?;
        Ok(GPU { pro_que: Arc::new(pro_que) })
    }

    pub fn buffer(&self, size: usize) -> ocl::Result<Buffer<f32>> {
        Buffer::<f32>::builder()
            .queue(self.pro_que.queue().clone())
            .len(size)
            .fill_val(0.0f32)
            .build()
    }

    pub fn write(&self, buf: &Buffer<f32>, data: &[f32]) -> ocl::Result<()> {
        buf.write(data).enq()?;
        Ok(())
    }

    pub fn read(&self, buf: &Buffer<f32>, out: &mut [f32]) -> ocl::Result<()> {
        buf.read(out).enq()?;
        Ok(())
    }
}
