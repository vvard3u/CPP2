cmake_minimum_required(VERSION 3.10)
project(MatrixMultiplication LANGUAGES CXX CUDA)

# Set policy for CUDA architectures if available
if(POLICY CMP0104)
  cmake_policy(SET CMP0104 NEW)
endif()

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3")

set(CMAKE_CUDA_STANDARD 11)
set(CMAKE_CUDA_STANDARD_REQUIRED True)
set(CMAKE_CUDA_FLAGS_RELEASE "${CMAKE_CUDA_FLAGS_RELEASE} -O3")

# Supported CUDA architectures for 13.x (starting from 75; adjust based on your GPU if known)
set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90")

add_executable(naive_matrix main_naive.cpp)

add_executable(vectorized_matrix main_vectorized.cpp)
if(MSVC)
  target_compile_options(vectorized_matrix PRIVATE /arch:AVX2)
else()
  target_compile_options(vectorized_matrix PRIVATE -mavx2 -mfma)
endif()

add_executable(cuda_naive cuda_naive.cu)
set_target_properties(cuda_naive PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(cuda_opt cuda_opt.cu)
set_target_properties(cuda_opt PROPERTIES CUDA_SEPARABLE_COMPILATION ON)