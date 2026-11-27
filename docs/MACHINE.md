# Machine Specifications

Recorded during environment setup:

- **CPU:** AMD Ryzen 5 7535HS with Radeon Graphics
- **Physical Cores:** 6
- **Logical Processors (Threads):** 12
- **Total RAM:** 15,557 MB (~15.19 GiB)
- **GPU / Accelerator Status:** Integrated AMD Radeon Graphics only; no discrete CUDA GPU. Inference runs strictly on CPU (`onnxruntime` `CPUExecutionProvider`).
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`, `AMD64`)
- **Python:** Python 3.14.3 (`.venv`)
- **Key Packages (`requirements.txt`):**
  - `numpy==2.3.5`
  - `onnx==1.23.2`
  - `onnxruntime==1.31.1`
  - `opencv-python-headless==4.14.0.94`
  - `psutil==7.2.2`
  - `pytest==9.1.1`
