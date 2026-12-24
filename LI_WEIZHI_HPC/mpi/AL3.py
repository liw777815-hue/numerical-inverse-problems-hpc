
import numpy as np
from mpi4py import MPI


comm = MPI.COMM_WORLD
numprocs = comm.Get_size()
num_row = num_col = int(np.sqrt(numprocs))

dims = (num_row, num_col)
comm_cart = comm.Create_cart(dims, periods=(True, True), reorder=True)
rank_cart = comm_cart.Get_rank()
my_row, my_col = comm_cart.Get_coords(rank_cart)
comm_col = comm_cart.Split(rank_cart % num_col, rank_cart)
comm_row = comm_cart.Split(rank_cart // num_row, rank_cart)


def auxiliary_arrays(M, num):
    ave, res = divmod(M, num)
    rcounts = np.empty(num, dtype=np.int32)
    displs = np.empty(num, dtype=np.int64)
    for k in range(num):
        if k < res:
            rcounts[k] = ave + 1
        else:
            rcounts[k] = ave
        if k == 0:
            displs[k] = 0
        else:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs
M = N = 10
rcounts_M, displs_M = auxiliary_arrays(M, num_row)
rcounts_N, displs_N = auxiliary_arrays(N, num_col)
M_part = rcounts_M[my_row]
N_part = rcounts_N[my_col]

# A_part = np.array([np.random.default_rng(42 + int(i)).integers(-5, 6, N)[cols] for i in rows],dtype=float)
A_part = np.ones ((M_part,N_part),dtype = np.float64)

eps = 1e-10


def owner(k, displs):
    for p in range(len(displs)):
        if k >= displs[p] and (p == len(displs) - 1 or k < displs[p + 1]):
            return p
def maxloc_col(j):
    j_owner = owner(j, displs_N)
    if my_col == j_owner:
        indices = np.flatnonzero(I[rows])
        if indices.size > 0:
            values = np.abs(residual_column(j)[indices])
            k = np.argmax(values)
            send_pair[0] = (values[k], rows[indices[k]])
        else:
            send_pair[0] = (-np.inf, M)
        comm_col.Allreduce([send_pair, 1, MPI.DOUBLE_INT],[recv_pair, 1, MPI.DOUBLE_INT],op=MPI.MAXLOC)
    comm_row.Bcast(recv_pair["index"], root=j_owner)
    return int(recv_pair["index"][0])
def maxloc_row(i):
    i_owner = owner(i, displs_M)
    res_row = None
    if my_row == i_owner:
        res_row = residual_row(i)
        indices = np.flatnonzero(J[cols])
        if indices.size > 0:
            values = np.abs(res_row[indices])
            k = np.argmax(values)
            send_pair[0] = (values[k], cols[indices[k]])
        else:
            send_pair[0] = (-np.inf, N)
        comm_row.Allreduce([send_pair, 1, MPI.DOUBLE_INT],[recv_pair, 1, MPI.DOUBLE_INT],op=MPI.MAXLOC)
    comm_col.Bcast(recv_pair["index"], root=i_owner)
    return recv_pair["index"][0], res_row
def residual_column(j):
    return ( A_part[:, j - displs_N[my_col]]- B[:, :r] @ C[j - displs_N[my_col], :r])
def residual_row(i):
    return (A_part[i - displs_M[my_row], :]- C[:, :r] @ B[i - displs_M[my_row], :r])


# def bc_norm():
#     local = np.zeros((2, r, r), dtype=np.float64)
#     gram = np.empty_like(local)
#     norm_BC = np.zeros(1)
#     if my_col == 0:
#         local[0] = B[:, :r].T @ B[:, :r]
#         comm_col.Allreduce(local[0], gram[0], op=MPI.SUM)
#     if my_row == 0:
#         local[1] = C[:, :r].T @ C[:, :r]
#         comm_row.Allreduce(local[1], gram[1], op=MPI.SUM)
#     # comm_cart.Allreduce(local, gram, op=MPI.SUM)
#     if rank_cart == 0:
#         norm_BC = np.sqrt(np.sum(gram[0] * gram[1]))
#     comm_cart.Bcast( norm_BC ,root = 0 )
#     return norm_BC


# def bc_norm():
#     local = np.empty((2, r, r), dtype=np.float64)
#     start = M_part * my_col // num_col
#     end = M_part * (my_col + 1) // num_col
#     local[0] = B[start:end, :r].T @ B[start:end, :r]
#     start = N_part * my_row // num_row
#     end = N_part * (my_row + 1) // num_row
#     local[1] = C[start:end, :r].T @ C[start:end, :r]
#     gram = np.empty_like(local)
#     comm_cart.Allreduce(local, gram, op=MPI.SUM)
#     return np.sqrt(np.sum(gram[0] * gram[1]))
if rank_cart == 0:
    # A_full = np.array([np.random.default_rng(42 + i).integers(-5, 6, N) for i in range(M)])
    # # print(" A：\n", A_full)
    A_full = np.ones((M,N),dtype = np.float64)
r = 0
seed = np.zeros(1, dtype=np.int32)
R_max =  N
r_old = 1
B = np.empty((M_part, r_old), dtype=np.float64, order="F")
C = np.empty((N_part, r_old), dtype=np.float64, order="F")
I = np.ones(M, dtype=bool)
J = np.ones(N, dtype=bool)
rows = np.arange(displs_M[my_row], displs_M[my_row] + M_part)
cols = np.arange(displs_N[my_col], displs_N[my_col] + N_part)

norm2_BC=0.0
norm_BC=0.0
local = np.empty(2 * R_max + 2, dtype=np.float64)
gram = np.empty_like(local)

B_start = M_part * my_col // num_col
B_end = M_part * (my_col + 1) // num_col

C_start = N_part * my_row // num_row
C_end = N_part * (my_row + 1) // num_row

send_pair = np.empty(1, dtype=np.dtype([("value", np.float64), ("index", np.intc)], align=True))
recv_pair = np.empty_like(send_pair)

if rank_cart == 0:
    seed[0] = 2026
comm_cart.Bcast(seed, root=0)
rng = np.random.default_rng(seed[0])#相同的seed（密码）生成同样的数字
j = rng.choice(np.flatnonzero(J)) #得到J中非零元素的下标并生成数组，从中选取相同的j
while r < R_max:
    for _ in range(2):
        i = maxloc_col(j)
        j,res_row  = maxloc_row(i)
        # if my_col == owner(j, displs_N):
        #     mask = I[rows]
        #     i = maxloc(residual_column(j)[mask], rows[mask])
        # else:
        #     i = maxloc(np.empty(0), np.empty(0, dtype=int))
        # if my_row == owner(i, displs_M):
        #     mask = J[cols]
        #     j = maxloc(residual_row(i)[mask], cols[mask])
        # else:
        #     j = maxloc(np.empty(0), np.empty(0, dtype=int))
    pivot = np.zeros(1, dtype=np.float64)
    if my_row == owner(i, displs_M) and my_col == owner(j, displs_N):
        # i_loc = i - displs_M[my_row]
        j_loc = j - displs_N[my_col]
        # pivot[0] = A_part[i_loc, j_loc] - B[i_loc, :r] @ C[j_loc, :r]
        pivot[0] = res_row[j_loc]
    comm_cart.Bcast(pivot,root=comm_cart.Get_cart_rank((owner(i, displs_M), owner(j, displs_N))))
    estimate = abs(pivot[0]) * np.sqrt((M - r - 1) * (N - r - 1) )
    if estimate <= eps * norm_BC:
        if rank_cart == 0:
            print(f"r={r}")
        break
    b = np.empty(M_part, dtype=np.float64)
    if my_col == owner(j, displs_N):
        b[:] = residual_column(j)
    comm_row.Bcast(b, root=owner(j, displs_N))
    c = np.empty(N_part, dtype=np.float64)
    if my_row == owner(i, displs_M):
        c[:] = res_row / pivot[0]
    comm_col.Bcast(c, root=owner(i, displs_M))
    B[:, r] = b
    C[:, r] = c
    I[i] = False
    J[j] = False

    local[:r] = B[B_start:B_end, :r].T @ b[B_start:B_end]
    local[r:2 * r] = C[C_start:C_end, :r].T @ c[C_start:C_end]
    local[2 * r] = b[B_start:B_end] @ b[B_start:B_end]
    local[2 * r + 1] = c[C_start:C_end] @ c[C_start:C_end]
    comm_cart.Allreduce(local[:2 * r + 2], gram[:2 * r + 2], op=MPI.SUM)
    norm2_BC += 2 * (gram[:r] @ gram[r:2 * r]) + gram[2 * r] * gram[2 * r + 1]
    norm_BC = np.sqrt(norm2_BC)

    r += 1
    if r == r_old:
        r_new = 2 * r_old
        B2 = np.zeros((M_part, r_new))
        B2[:, :r] = B[:, :r]
        B = B2
        C2 = np.zeros((N_part, r_new))
        C2[:, :r] = C[:, :r]
        C = C2
        r_old = r_new
B = B[:,:r]
C = C[:,:r]


# if rank_cart == 0:
#     print(f"r={r}, (i,j)=({i},{j}), estimate={estimate:.3e}")
# print((A_part-B[:, :r] @ C[:, :r].T).astype(int), rank_cart)




# if my_col == 0:
#     T_B_local = np.linalg.qr(B, mode="r")
#     T_B_stack = np.empty((num_row * r, r))
#     comm_col.Allgather(T_B_local, T_B_stack)
#     T_B = np.linalg.qr(T_B_stack, mode="r")
# if my_row == 0:
#     Q_C_local , T_C_local = np.linalg.qr(C, mode="reduced")
#     T_C_stack = np.empty((num_col * r, r))
#     comm_row.Allgather(T_C_local, T_C_stack)
#     Q_C_small, T_C = np.linalg.qr(T_C_stack, mode="reduced")
#     Q_C_part = Q_C_local @ Q_C_small[my_col * r:(my_col + 1) * r,:]
# if rank_cart == 0:
#     U_hat, sigma, V_hat_T = np.linalg.svd(T_B @ T_C.T, full_matrices=False)
#     V_hat = V_hat_T.T.copy()
# else:
#     V_hat = np.empty((r, r))
#     sigma = np.empty(r)
#
# comm_cart.Bcast(V_hat, root=0)
# comm_cart.Bcast(sigma, root=0)
# lam = 4.1 * 10 ** (-26)
# d = sigma**2 / (sigma**2 + lam**2)
# z_part = np.empty(N_part)
# if my_row == 0:
#     V_part = Q_C_part @ V_hat
#     c_local = np.dot(V_part.T, u_part)
#     c = np.empty(r)
#     comm_row.Allreduce(c_local, c, op=MPI.SUM)
#     z_part = (u_part - np.dot(V_part, d * c)) / lam ** 2
