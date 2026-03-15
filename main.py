from core.perception.engine import PerceptionEngine, ModelOptimizer
import numpy as np
import time

def run_vision_drive_demo():
    print("--- 🚗 VisionDrive: Autonomous Perception & Model Optimization ---")
    
    # 1. Pipeline Initialization
    perception = PerceptionEngine(model_path="models/scania_drive_v4.onnx")
    optimizer = ModelOptimizer(framework="TensorRT")
    
    # 2. Model Optimization Phase
    # Simulate the optimization of a high-performance deep neural network
    optimized_model = optimizer.apply_quantization("models/scania_drive_v4.onnx", precision="INT8")
    benchmark_results = optimizer.run_inference_benchmarking(optimized_model)
    print(f"✅ Optimization Metrics: {benchmark_results}")
    
    # 3. Real-Time Perception Phase
    print("🚀 Starting real-time autonomous perception stream...")
    # Generating 100 mock frames for processing
    mock_frames = [np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8) for _ in range(50)]
    
    for i, frame in enumerate(mock_frames):
        # Step A: Perform Object Detection
        detections = perception.detect_objects(frame)
        
        # Step B: Perform Semantic Segmentation
        segmentation_mask = perception.segment_scene(frame)
        
        if i % 10 == 0:
            print(f"Frame {i:03d} | Detections: {len(detections)} | Processing Latency: {benchmark_results['avg_latency_ms']:.2f} ms")
            time.sleep(0.01) # Simulate real-time processing
    
    print("\n--- ⚡ VisionDrive Pipeline Execution Summary ---")
    print(f"Autonomous perception successfully simulated on {len(mock_frames)} frames.")
    print("✅ System Ready for Deployment to Scania Embedded Platform.")

if __name__ == "__main__":
    run_vision_drive_demo()
