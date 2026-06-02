#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

using namespace cv;
using namespace std;

__global__ void grayscaleKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height,
    int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height)
    {
        int idx = (y * width + x) * channels;

        unsigned char blue = input[idx];
        unsigned char green = input[idx + 1];
        unsigned char red = input[idx + 2];

        unsigned char gray =
            0.299f * red +
            0.587f * green +
            0.114f * blue;

        output[y * width + x] = gray;
    }
}

int main()
{
    Mat image = imread("data/Lena.png");

    if (image.empty())
    {
        cout << "Image not found" << endl;
        return -1;
    }

    int width = image.cols;
    int height = image.rows;
    int channels = image.channels();

    int inputSize = width * height * channels;
    int outputSize = width * height;

    unsigned char *d_input, *d_output;

    cudaMalloc((void**)&d_input, inputSize);
    cudaMalloc((void**)&d_output, outputSize);

    cudaMemcpy(
        d_input,
        image.data,
        inputSize,
        cudaMemcpyHostToDevice);

    dim3 threads(16, 16);

    dim3 blocks(
        (width + 15) / 16,
        (height + 15) / 16);

    grayscaleKernel<<<blocks, threads>>>(
        d_input,
        d_output,
        width,
        height,
        channels);

    cudaDeviceSynchronize();

    Mat grayImage(height, width, CV_8UC1);

    cudaMemcpy(
        grayImage.data,
        d_output,
        outputSize,
        cudaMemcpyDeviceToHost);

    imwrite("data/output.png", grayImage);

    cout << "Grayscale conversion completed" << endl;

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}