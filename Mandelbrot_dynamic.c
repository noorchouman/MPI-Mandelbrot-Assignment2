#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define MAX_ITER 255
#define TAG_WORK 1
#define TAG_STOP 2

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

    double start_time = MPI_Wtime();

    if (rank == 0) {
        int (*image)[WIDTH] = malloc(HEIGHT * WIDTH * sizeof(int));
        int next_row = 0;

        for (int worker = 1; worker < size; worker++) {
            MPI_Send(&next_row, 1, MPI_INT, worker, TAG_WORK, MPI_COMM_WORLD);
            next_row++;
        }

        int row;
        while (next_row < HEIGHT) {
            MPI_Status status;
            int buffer[WIDTH];

            MPI_Recv(buffer, WIDTH, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &status);

            int worker = status.MPI_SOURCE;
            int completed_row;
            MPI_Recv(&completed_row, 1, MPI_INT, worker, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &status);

            for (int j = 0; j < WIDTH; j++)
                image[completed_row][j] = buffer[j];

            MPI_Send(&next_row, 1, MPI_INT, worker, TAG_WORK, MPI_COMM_WORLD);
            next_row++;
        }

        for (int worker = 1; worker < size; worker++) {
            int dummy = -1;
            MPI_Send(&dummy, 1, MPI_INT, worker, TAG_STOP, MPI_COMM_WORLD);
        }

        FILE *pgm = fopen("mandelbrot_dynamic.pgm", "w");
        fprintf(pgm, "P2\n%d %d\n255\n", WIDTH, HEIGHT);
        for (int i = 0; i < HEIGHT; i++) {
            for (int j = 0; j < WIDTH; j++)
                fprintf(pgm, "%d ", image[i][j]);
            fprintf(pgm, "\n");
        }

        fclose(pgm);
        free(image);

    } else {
        while (1) {
            MPI_Status status;
            int row;

            MPI_Recv(&row, 1, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            if (status.MPI_TAG == TAG_STOP)
                break;

            int buffer[WIDTH];
            for (int j = 0; j < WIDTH; j++) {
                struct complex c;
                c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
                c.imag = (row - HEIGHT / 2.0) * 4.0 / HEIGHT;
                buffer[j] = cal_pixel(c);
            }

            MPI_Send(buffer, WIDTH, MPI_INT, 0, 0, MPI_COMM_WORLD);
            MPI_Send(&row, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
        }
    }

    double end_time = MPI_Wtime();

    if (rank == 0)
        printf("DYNAMIC: Time = %f seconds\n", end_time - start_time);

    MPI_Finalize();
    return 0;
}


