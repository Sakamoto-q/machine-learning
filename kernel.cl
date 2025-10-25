__kernel void forward_kernel(
    __global const float* weights,
    __global const float* bias,
    __global const float* input,
    __global float* output,
    const uint input_size,
    const uint output_size,
    const uint batch_size
) {
    int out_idx = get_global_id(0);
    int batch_idx = get_global_id(1);

    if (out_idx >= output_size || batch_idx >= batch_size) return;

    float sum = 0.0f;
    for (int i = 0; i < input_size; i++) {
        sum += input[batch_idx * input_size + i] * weights[i * output_size + out_idx];
    }
    sum += bias[out_idx];

    output[batch_idx * output_size + out_idx] = fmax(0.0f, sum);
}

__kernel void backward_kernel(
    __global float* weights,
    __global float* bias,
    __global const float* input,
    __global const float* output,
    __global const float* grad_output,
    __global float* grad_input,
    const uint input_size,
    const uint output_size,
    const uint batch_size,
    const float learning_rate
) {
    int out_idx = get_global_id(0);
    int batch_idx = get_global_id(1);

    if (out_idx >= output_size || batch_idx >= batch_size) return;

    int input_base = batch_idx * input_size;
    int output_base = batch_idx * output_size;

    float grad = grad_output[output_base + out_idx];
    float y = output[output_base + out_idx];
    if (y <= 0.0f) grad = 0.0f;

    for (int i = 0; i < input_size; i++) {
        float delta = grad * weights[i * output_size + out_idx];
        grad_input[input_base + i] += delta;
        weights[i * output_size + out_idx] -= learning_rate * grad * input[input_base + i];
    }

    bias[out_idx] -= learning_rate * grad;
}

__kernel void mse_loss_kernel(
    __global const float* predictions,
    __global const float* targets,
    __global float* loss,
    const uint size
) {
    int idx = get_global_id(0);
    if (idx >= size) return;

    float diff = predictions[idx] - targets[idx];
    loss[idx] = diff * diff;
}
