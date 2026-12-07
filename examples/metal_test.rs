use metal::*;
use std::time::Instant;

fn cpu_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for x in 0..k {
                sum += a[i * k + x] * b[x * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

fn main() {
    let m = 512;
    let n = 512;
    let k = 512;

    println!("生成测试数据 {}x{} @ {}x{}...", m, k, k, n);
    let a = vec![1.0f32; m * k];
    let b = vec![2.0f32; k * n];

    // 1. CPU 测试
    println!("Running CPU...");
    let start = Instant::now();
    let c_cpu = cpu_matmul(&a, &b, m, n, k);
    println!("CPU time: {:?}", start.elapsed());

    // 2. GPU 测试
    println!("Running Metal GPU...");
    let device = Device::system_default().expect("No Metal device found");
    let command_queue = device.new_command_queue();

    // 编译 Shader
    let src = std::fs::read_to_string("shaders/matmul.metal").unwrap();
    let options = CompileOptions::new();
    let library = device.new_library_with_source(&src, &options).unwrap();
    let function = library.get_function("matmul_kernel", None).unwrap();
    let pipeline = device.new_compute_pipeline_state_with_function(&function).unwrap();

    // 分配 Buffer
    let size_a = (m * k * 4) as u64;
    let size_b = (k * n * 4) as u64;
    let size_c = (m * n * 4) as u64;

    let buffer_a = device.new_buffer_with_data(
        a.as_ptr() as *const _, size_a, MTLResourceOptions::StorageModeShared,
    );
    let buffer_b = device.new_buffer_with_data(
        b.as_ptr() as *const _, size_b, MTLResourceOptions::StorageModeShared,
    );
    let buffer_c = device.new_buffer(size_c, MTLResourceOptions::StorageModeShared);

    // 准备参数
    let mut dims = [m as u32, n as u32, k as u32];

    let command_buffer = command_queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(&buffer_a), 0);
    encoder.set_buffer(1, Some(&buffer_b), 0);
    encoder.set_buffer(2, Some(&buffer_c), 0);
    encoder.set_bytes(3, 4, &dims[0] as *const u32 as *const _);
    encoder.set_bytes(4, 4, &dims[1] as *const u32 as *const _);
    encoder.set_bytes(5, 4, &dims[2] as *const u32 as *const _);

    // 派发线程
    let threads_per_grid = MTLSize { width: n as u64, height: m as u64, depth: 1 };
    let threads_per_threadgroup = MTLSize { width: 16, height: 16, depth: 1 };
    encoder.dispatch_threads(threads_per_grid, threads_per_threadgroup);
    encoder.end_encoding();

    let start = Instant::now();
    command_buffer.commit();
    command_buffer.wait_until_completed();
    println!("GPU time: {:?}", start.elapsed());

    // 验证结果
    let ptr_c = buffer_c.contents() as *const f32;
    let c_gpu = unsafe { std::slice::from_raw_parts(ptr_c, m * n) };
    
    let mut max_err = 0.0f32;
    for i in 0..m * n {
        let diff = (c_cpu[i] - c_gpu[i]).abs();
        if diff > max_err { max_err = diff; }
    }
    println!("Max error: {}", max_err);
    assert!(max_err < 1e-4, "GPU 计算结果与 CPU 不一致");
    println!("✅ Metal GPU 测试通过！");
}
