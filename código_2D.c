#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

double JACOBI(int i, int j, double **phi, double **rho) {
    return 0.25 * (
        phi[i+1][j] + phi[i-1][j] +
        phi[i][j+1] + phi[i][j-1] -
        rho[i][j]
    );
}

int main(int argc, char *argv[]) {

    //-----------------------------
    // 1. Inicializar MPI
    //-----------------------------
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    //-----------------------------
    // CHECK DE ARGUMENTOS
    //-----------------------------

    if (argc < 3) {
        if (rank == 0)
            printf("Uso: %s px py\n", argv[0]);

        MPI_Finalize();
        return 0;
    }


    int px = atoi(argv[1]);
    int py = atoi(argv[2]);


    if (px * py != size) {
        if (rank == 0)
            printf("Error: px * py debe ser igual al número de procesos.\n");

        MPI_Finalize();
        return 0;
    }



    //-----------------------------
    // 2. Parámetros globales
    //-----------------------------
    const int N = 512;              // tamaño global de la malla
    const int nx_local = N / px;  // partición 1D simple (por filas)
    const int ny_local = N / py;
    const double tolerancia = 1e-1;

    int row = rank / py;
    int col = rank % py;
    int north, south, west, east;

    if (N % px != 0 || N % py != 0) {
        if (rank == 0) printf("N debe ser divisible por px y py\n");
        MPI_Finalize();
        return 0;
    }

    //-----------------------------
    // 3. Reservar memoria (phi, phi_new, rho)
    //-----------------------------
    double **phi = malloc((nx_local + 2) * sizeof(double*));
    double **phi_new = malloc((nx_local + 2) * sizeof(double*));
    double **rho = malloc((nx_local + 2) * sizeof(double*));

    for (int i = 0; i < nx_local + 2; i++) {
        phi[i] = calloc(ny_local + 2, sizeof(double));
        phi_new[i] = calloc(ny_local + 2, sizeof(double));
        rho[i] = calloc(ny_local + 2, sizeof(double));
    }

    //-----------------------------
    // 4. Inicializar rho (fuente)
    //-----------------------------
    double A = 1.0;
    double x0 = N / 2.0;
    double y0 = N / 2.0;
    double sigma = 10.0;

    for (int i = 1; i <= nx_local; i++) {
        for (int j = 1; j <= ny_local; j++) {

            // coordenadas globales
            int global_i = row * nx_local + i;
            int global_j = col * ny_local + j;

            double dx = global_i - x0;
            double dy = global_j - y0;

            rho[i][j] = A * exp(-(dx*dx + dy*dy) / (2.0 * sigma * sigma));
        }
    }


    //-----------------------------
    // 5. Inicializar phi
    //-----------------------------
    for (int i = 0; i <= nx_local+1; i++) {
        for (int j = 0; j <= ny_local+1; j++) {
            phi[i][j] = 0.0;
        }
    }



    north = (row == 0) ? MPI_PROC_NULL : rank - py;

    south = (row == px - 1) ? MPI_PROC_NULL : rank + py;

    west  = (col == 0) ? MPI_PROC_NULL : rank - 1;

    east  = (col == py - 1) ? MPI_PROC_NULL : rank + 1; 

 


    MPI_Datatype column_type;

    MPI_Type_vector(
        nx_local,      // cantidad de elementos de la columna
        1,             // un double por fila
        ny_local + 2,  // salto entre filas
        MPI_DOUBLE,
        &column_type
    );

    MPI_Type_commit(&column_type);

    double error_global, error_local;
    MPI_Request req[8];
    error_global = 1e9;


    int iter = 0;
    double t0 = MPI_Wtime();
    while (error_global > tolerancia) {

        //-----------------------------------
        // 1. iniciar intercambio de halos
        //-----------------------------------

        MPI_Isend(&phi[1][1], ny_local, MPI_DOUBLE,
              north, 0, MPI_COMM_WORLD, &req[0]);

        MPI_Irecv(&phi[0][1], ny_local, MPI_DOUBLE,
              north, 1, MPI_COMM_WORLD, &req[1]);

        MPI_Isend(&phi[nx_local][1], ny_local, MPI_DOUBLE,
              south, 1, MPI_COMM_WORLD, &req[2]);

        MPI_Irecv(&phi[nx_local+1][1], ny_local, MPI_DOUBLE,
              south, 0, MPI_COMM_WORLD, &req[3]);

        MPI_Isend(&phi[1][1], 1, column_type,
              west, 2, MPI_COMM_WORLD, &req[4]);

        MPI_Irecv(&phi[1][0], 1, column_type,
              west, 3, MPI_COMM_WORLD, &req[5]);

        MPI_Isend(&phi[1][ny_local], 1, column_type,
              east, 3, MPI_COMM_WORLD, &req[6]);

        MPI_Irecv(&phi[1][ny_local+1], 1, column_type,
              east, 2, MPI_COMM_WORLD, &req[7]);

        //-----------------------------------
        // 2. calcular puntos interiores
        //-----------------------------------

        for (int i = 2; i <= nx_local-1; i++) {
            for (int j = 2; j <= ny_local-1; j++) {

                phi_new[i][j] = JACOBI(i, j, phi, rho);
            }
        }

        //-----------------------------------
        // 3. esperar halos
        //-----------------------------------

        MPI_Waitall(8, req, MPI_STATUSES_IGNORE);



        //-----------------------------------
        // 5. calcular columnas frontera
        //-----------------------------------

        for (int j=1; j<=ny_local; j++) {
            phi_new[1][j] = JACOBI(1, j, phi, rho);
            phi_new[nx_local][j] = JACOBI(nx_local, j, phi, rho);
        }

        //-----------------------------------
        // 5. calcular filas frontera
        //-----------------------------------

        for (int i=2; i<=nx_local-1; i++) {
            phi_new[i][1]        = JACOBI(i, 1, phi, rho);
            phi_new[i][ny_local] = JACOBI(i, ny_local, phi, rho);
        }

        //-----------------------------------
        // 8. calcular error local
        //-----------------------------------

        error_local = 0.0;

        for (int i = 1; i <= nx_local; i++) {
            for (int j = 1; j <= ny_local; j++) {

                double diff =
                    fabs(phi_new[i][j] - phi[i][j]);

                if (diff > error_local)
                    error_local = diff;
            }
        }

        //-----------------------------------
        // 9. error global
        //-----------------------------------

        MPI_Allreduce(
            &error_local,
            &error_global,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            MPI_COMM_WORLD
        );

        //-----------------------------------
        // 10. swap
        //-----------------------------------

        double **tmp = phi;
        phi = phi_new;
        phi_new = tmp;

        iter++;
    }

    double t1 = MPI_Wtime();
    double tiempo = t1 - t0;

    if (rank == 0) {

        printf("Convergencia alcanzada.\n");
        printf("Iteraciones : %d\n", iter);
        printf("Error final : %e\n", error_global);
        printf("Tiempo      : %.6f s\n", tiempo);

    }

    MPI_Finalize();
    return 0;
}