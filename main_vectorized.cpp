#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>
#include <immintrin.h>

#define CLS 64  // Cache line size in bytes (typical for x86)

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

Matrix multiplyVectorized(const Matrix& A, const Matrix& B, int rowsA, int colsA, int colsB) {
    Matrix C(rowsA * colsB, 0.0f);

    const int SM = CLS / sizeof(float);  // Block size ~16 for float

    for (int i = 0; i < rowsA; i += SM) {
        for (int j = 0; j < colsB; j += SM) {
            for (int k = 0; k < colsA; k += SM) {
                int i_max = std::min(i + SM, rowsA);
                int j_max = std::min(j + SM, colsB);
                int k_max = std::min(k + SM, colsA);

                for (int i2 = i; i2 < i_max; ++i2) {
                    float* rres = &MAT(C, rowsA, colsB, i2, j);
                    const float* rmul1 = &MAT(A, rowsA, colsA, i2, k);

                    _mm_prefetch(const_cast<char*>(reinterpret_cast<const char*>(&rmul1[8])), _MM_HINT_NTA);

                    for (int k2 = k; k2 < k_max; ++k2) {
                        __m256 m1d = _mm256_broadcast_ss(&rmul1[k2 - k]);  // Duplicate scalar to vector
                        const float* rmul2 = &MAT(B, colsA, colsB, k2, j);

                        int j2 = j;
                        for (; j2 + 7 < j_max; j2 += 8) {
                            __m256 m2 = _mm256_loadu_ps(&rmul2[j2 - j]);
                            __m256 r2 = _mm256_loadu_ps(&rres[j2 - j]);
                            __m256 prod = _mm256_mul_ps(m2, m1d);
                            __m256 sum = _mm256_add_ps(prod, r2);
                            _mm256_storeu_ps(&rres[j2 - j], sum);
                        }

                        // Handle remainder for j2
                        for (; j2 < j_max; ++j2) {
                            rres[j2 - j] += rmul1[k2 - k] * rmul2[j2 - j];
                        }
                    }
                }
            }
        }
    }

    return C;
}

int main() {
    std::ofstream output("vectorized_results.csv");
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
        Matrix C = multiplyVectorized(A, B, rowsA, colsA, colsB);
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
    std::cout << "Results written to vectorized_results.csv" << std::endl;
    return 0;
}