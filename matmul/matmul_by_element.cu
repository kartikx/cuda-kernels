#include <vector>
#include <iostream>
#include <stdio.h>

using namespace std;

__global__ void matmul(int* A_d, int* B_d, int* C_d, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int sum = 0;
    if (row < N && col < N) {
        for (int k=0; k<N; k++) {
            sum += A_d[row*N+k] * B_d[k*N+col];
        }
        C_d[row*N+col] = sum;
    }
}

void hostMatMul(int* A, int* B, int* C, int N) {
    for (int i=0; i<N; i++) {
        for (int j=0; j<N; j++) {
            int sum = 0;
            for (int k=0; k<N; k++) {
                sum += A[i*N+k] * B[k*N+j];
            }
            C[i*N+j] = sum;
        }
    }
}

void printMatrix(int* A, int N) {
    for (int i=0; i<N; i++) {
        for (int j=0; j<N; j++) {
            cout << A[i*N+j] << " ";
        }
        cout << endl;
    }
}

void checkError(cudaError_t err) {
    if (err != cudaSuccess) {
        cout << "ERROR: " << cudaGetErrorString(err) << endl;
        exit(1);
    }
}

int main() {
    cout << "Starting ..." << endl;

    int N = 16;
    size_t input_size = N * N * sizeof(int);
    int* A = (int*)malloc(input_size);
    int* B = (int*)malloc(input_size);
    int* C_host = (int*)malloc(input_size);

    for (int i=0; i<N; i++) {
        for (int j=0; j<N; j++) {
            A[i*N+j] = i + j + 1;
            B[i*N+j] = i + j + 1;
        }
    }

    // cout << "Printing A" << endl;
    // printMatrix(A, N);

    // cout << "Printing B" << endl;
    // printMatrix(B, N);

    hostMatMul(A, B, C_host, N);

    // cout << "Printing C" << endl;
    // printMatrix(C, N);

    int *A_d, *B_d, *C_d;

    // Can these be moved into a function? Will need to be careful about passing pointers.
    cudaError_t err = cudaMalloc((void**)&A_d, input_size);
    checkError(err);

    err = cudaMalloc((void**)&B_d, input_size);
    checkError(err);

    err = cudaMalloc((void**)&C_d, input_size);
    checkError(err);

    err = cudaMemcpy(A_d, A, input_size, cudaMemcpyHostToDevice);
    checkError(err);

    err = cudaMemcpy(B_d, B, input_size, cudaMemcpyHostToDevice);
    checkError(err);

    int TILE_SIZE = 4;
    dim3 dimGrid((N-1) / TILE_SIZE + 1, (N-1)/TILE_SIZE + 1, 1);
    dim3 dimBlock(TILE_SIZE, TILE_SIZE, 1);

    matmul<<<dimGrid, dimBlock>>>(A_d, B_d, C_d, N);

    cudaDeviceSynchronize();

    int* C_cuda = (int*) malloc(input_size);
    err = cudaMemcpy(C_cuda, C_d, input_size, cudaMemcpyDeviceToHost);

    // printMatrix(C_cuda, N);

    bool allEqual = true;
    for (int i=0; i<N; i++) {
        for (int j=0; j<N; j++) {
            if (C_cuda[i*N+j] != C_host[i*N+j]) {
                allEqual = false;
                printf("%d %d\n", i, j);
                break;
            }
        }
    }

    allEqual ? printf("Correct\n") : printf("Wrong\n");

    cudaFree(&A_d);
    cudaFree(&B_d);
    cudaFree(&C_d);
    free(A);
    free(B);
    free(C_host);
    free(C_cuda);
}