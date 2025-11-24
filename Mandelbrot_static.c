#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define MAX_ITER 255

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c) {
    double z_real = 0, z_imag = 0, z_real2, z_imag2, lengthsq;
    int iter = 0;

    do {
        z_real2 = z_real * z_real;
        z_imag2 = z_imag * z_imag;
        z_imag = 2 * z_real * z_imag + c.imag;
        z_real = z_real2 - z_imag2 + c.real;
        lengthsq = z_real2 + z_imag2;
        iter++;
    } while (iter < MAX_ITER && lengthsq < 4.0);

    return iter;
}

int main(int argc, char *argv[]) {
    int rank, size;
    int WIDTH = 640;
    int HEIGHT = 480;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rows_per_proc = HEIGHT / size;
    int start = rank * rows_per_proc;
    int end = (rank == size-1) ? HEIGHT : start + rows_per_proc;

    int local_height = end - start;
    int (*local_image)[WIDTH] = malloc(local_height * WIDTH * sizeof(int));

    double start_time = MPI_Wtime();

    for (int i = start; i < end; i++) {
        for (int j = 0; j < WIDTH; j++) {
            struct complex c;
            c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
            c.imag = (i - HEIGHT / 2.0) * 4.0 / HEIGHT;
            local_image[i - start][j] = cal_pixel(c);
        }
    }

   
// First gather local heights
int local_heights[size];
MPI_Gather(&local_height, 1, MPI_INT, local_heights, 1, MPI_INT, 0, MPI_COMM_WORLD);

int *recvcounts = NULL;
int *displs = NULL;

if (rank == 0) {
    recvcounts = malloc(size * sizeof(int));
    displs = malloc(size * sizeof(int));

    // Convert row counts → element counts
    for (int i = 0; i < size; i++)
        recvcounts[i] = local_heights[i] * WIDTH;

    // Build displacement array in ELEMENTS
    displs[0] = 0;
    for (int i = 1; i < size; i++)
        displs[i] = displs[i - 1] + recvcounts[i - 1];

    int *final_img = malloc(WIDTH * HEIGHT * sizeof(int));

    // Correct Gatherv
    MPI_Gatherv(local_image, local_height * WIDTH, MPI_INT,
                final_img, recvcounts, displs, MPI_INT,
                0, MPI_COMM_WORLD);

    // Write final image
    FILE *pgm = fopen("mandelbrot_static.pgm", "w");
    fprintf(pgm, "P2\n%d %d\n255\n", WIDTH, HEIGHT);
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++)
            fprintf(pgm, "%d ", final_img[i*WIDTH + j]);
        fprintf(pgm, "\n");
    }
    fclose(pgm);
    free(final_img);
} else {
    // Worker sends its chunk
    MPI_Gatherv(local_image, local_height * WIDTH, MPI_INT,
                NULL, NULL, NULL, MPI_INT,
                0, MPI_COMM_WORLD);
}

    

   

    double end_time = MPI_Wtime();

    if (rank == 0) {
        printf("STATIC: Time = %f seconds\n", end_time - start_time);
    }

    free(local_image);
    MPI_Finalize();
    return 0;
}


