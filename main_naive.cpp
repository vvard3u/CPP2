#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <fstream>

using Matrix = std::vector<std::vector<float>>;

Matrix generateRandomMatrix(int rows, int cols) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Matrix mat(rows, std::vector<float>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            mat[i][j] = dist(gen);
        }
    }
    return mat;
}

Matrix multiplyNaive(const Matrix& A, const Matrix& B) {
    int rowsA = A.size();
    int colsA = A[0].size();
    int colsB = B[0].size();

    Matrix C(rowsA, std::vector<float>(colsB, 0.0f));

    for (int i = 0; i < rowsA; ++i) {
        for (int j = 0; j < colsB; ++j) {
            for (int k = 0; k < colsA; ++k) {
                C[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return C;
}

int main() {
    std::ofstream output("naive_results.csv");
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
        Matrix C = multiplyNaive(A, B);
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
    std::cout << "Results written to naive_results.csv" << std::endl;
    return 0;
}