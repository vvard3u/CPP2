#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <cuda_runtime.h>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(1); \
    } \
}

#define TILE_WIDTH 16

using Matrix = std::vector<float>;  // Flat vector for contiguous memory

Matrix generateRandomMatrix(int rows, int cols) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Matrix mat(rows * cols);
    for (int i = 0; i < rows * cols; ++i) {
        mat[i] = dist(gen);
    }
    return mat;
}

// Access macro for flat matrix: mat[i * cols + j]
#define MAT(mat, rows, cols, i, j) (mat)[(i) * (cols) + (j)]

__global__ void multiplyOptimizedKernel(const float* A, const float* B, float* C, int rowsA, int colsA, int colsB) {
    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;

    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;

    float sum = 0.0f;

    for (int m = 0; m < (colsA + TILE_WIDTH - 1) / TILE_WIDTH; ++m) {
        if (row < rowsA && m * TILE_WIDTH + tx < colsA) {
            ds_A[ty][tx] = A[row * colsA + m * TILE_WIDTH + tx];
        } else {
            ds_A[ty][tx] = 0.0f;
        }

        if (col < colsB && m * TILE_WIDTH + ty < colsA) {
            ds_B[ty][tx] = B[(m * TILE_WIDTH + ty) * colsB + col];
        } else {
            ds_B[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            sum += ds_A[ty][k] * ds_B[k][tx];
        }

        __syncthreads();
    }

    if (row < rowsA && col < colsB) {
        C[row * colsB + col] = sum;
    }
}

Matrix multiplyCudaOptimized(const Matrix& A, const Matrix& B, int rowsA, int colsA, int colsB) {
    Matrix C(rowsA * colsB, 0.0f);

    float *d_A, *d_B, *d_C;
    size_t sizeA = rowsA * colsA * sizeof(float);
    size_t sizeB = colsA * colsB * sizeof(float);
    size_t sizeC = rowsA * colsB * sizeof(float);

    auto start_copy_to = std::chrono::high_resolution_clock::now();

    CHECK_CUDA(cudaMalloc(&d_A, sizeA));
    CHECK_CUDA(cudaMalloc(&d_B, sizeB));
    CHECK_CUDA(cudaMalloc(&d_C, sizeC));

    CHECK_CUDA(cudaMemcpy(d_A, A.data(), sizeA, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, B.data(), sizeB, cudaMemcpyHostToDevice));

    auto end_copy_to = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> copy_to_duration = end_copy_to - start_copy_to;
    double copy_to_ms = copy_to_duration.count();

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 numBlocks((colsB + TILE_WIDTH - 1) / TILE_WIDTH,
                   (rowsA + TILE_WIDTH - 1) / TILE_WIDTH);

    auto start_kernel = std::chrono::high_resolution_clock::now();
    multiplyOptimizedKernel<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, rowsA, colsA, colsB);
    CHECK_CUDA(cudaDeviceSynchronize());
    auto end_kernel = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> kernel_duration = end_kernel - start_kernel;
    double kernel_ms = kernel_duration.count();

    auto start_copy_from = std::chrono::high_resolution_clock::now();
    CHECK_CUDA(cudaMemcpy(C.data(), d_C, sizeC, cudaMemcpyDeviceToHost));
    auto end_copy_from = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> copy_from_duration = end_copy_from - start_copy_from;
    double copy_from_ms = copy_from_duration.count();

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    // For metrics, total time includes copy times
    double total_ms = copy_to_ms + kernel_ms + copy_from_ms;

    return C;
}

int main() {
    std::ofstream output("cuda_optimized_results.csv");
    if (!output.is_open()) {
        std::cerr << "Error opening file!" << std::endl;
        return 1;
    }
    output << "Size,RowsA,ColsA,ColsB,Time_ms,GFLOPS,MBps" << std::endl;

    for (int size = 100; size <= 2000; size += 100) {
        int rowsA = size;
        int colsA = 2 * size;
        int colsB = size;

        Matrix A = generateRandomMatrix(rowsA, colsA);
        Matrix B = generateRandomMatrix(colsA, colsB);

        auto start = std::chrono::high_resolution_clock::now();
        Matrix C = multiplyCudaOptimized(A, B, rowsA, colsA, colsB);
        auto end = std::chrono::high_resolution_clock::now();

        std::chrono::duration<double, std::milli> duration = end - start;
        double time_ms = duration.count();
        double time_s = time_ms / 1000.0;

        long long ops = 2LL * rowsA * colsA * colsB;
        double gflops = (ops / 1e9) / time_s;

        double mb = (static_cast<double>(rowsA) * colsA + colsA * colsB) * sizeof(float) / (1024.0 * 1024.0);
        double mbps = mb / time_s;

        output << size << "," << rowsA << "," << colsA << "," << colsB << ","
               << std::fixed << std::setprecision(2) << time_ms << "," << gflops << "," << mbps << std::endl;
    }

    output.close();
    std::cout << "Results written to cuda_optimized_results.csv" << std::endl;
    return 0;
}