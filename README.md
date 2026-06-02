# CUDA GPU-Accelerated Image Grayscale Converter

## Overview

This project demonstrates GPU-accelerated image processing using CUDA and OpenCV. The application converts a colored image into a grayscale image using CUDA kernels and parallel GPU computation.

The project highlights:
- CUDA kernel execution
- GPU memory allocation and transfer
- Parallel image processing
- OpenCV image handling

---

## Project Structure

### bin/
Contains compiled executable files.

### data/
Contains input and output images used for processing.

### lib/
Contains external libraries if needed.

### src/
Contains CUDA source code files.

---

## Technologies Used

- CUDA
- C++
- OpenCV
- NVIDIA GPU Computing

---

## Input

Input image:
<img width="833" height="625" alt="Lena" src="https://github.com/user-attachments/assets/7acf3e3c-a62f-442a-8bf6-033da665ad2f" />


---

## Output

Generated grayscale image:
<img width="1666" height="1250" alt="output" src="https://github.com/user-attachments/assets/4e7363ad-4d15-416e-888f-fb24590ec6b2" />


---

## Build Instructions

Run the following command:

```bash
make
```
---

## Run Instructions

Execute the program using:

```./bin/grayscale.exe```
