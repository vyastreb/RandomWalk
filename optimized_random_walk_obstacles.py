import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
import time

# Define barriers/obstacles here
def get_barrier(N, barrier_type="line"):
    if barrier_type == "line":
        bar = np.zeros((2*N+1, 2*N+1), dtype=np.int8)  # Use int8 for memory efficiency
        L = N//5
        D = N//5
        x0 = N-L
        x1 = N+L
        y = N+D
        bar[x0:x1+1, y] = 1  # Vectorized assignment
        return bar
    elif barrier_type == "box":
        bar = np.zeros((2*N+1, 2*N+1), dtype=np.int8)
        L = N//5
        D = N//5
        x0 = N-L
        x1 = N+L
        y0 = N-D
        y1 = N+D
        bar[x0, y0:y1+1] = 1  # Create a box obstacle
        bar[x1, y0:y1+1] = 1  # Create a box obstacle
        bar[x0:x1+1, y0] = 1
        bar[x0:x1+1, y1] = 1
        y_mid = (y0 + y1) // 2
        bar[x0, y_mid-1:y_mid+2] = 0  # Ensure corners are filled
        return bar
    elif barrier_type == "double_slit":
        bar = np.zeros((2*N+1, 2*N+1), dtype=np.int8)
        L = N//3
        x0 = N-L
        x1 = N+L
        slit_width = 3
        bar[x0, 0:N-2*slit_width] = 1
        bar[x0, N-slit_width:N+slit_width] = 1
        bar[x0, N+2*slit_width:2*N+1] = 1
        bar[x1, :] = 1
        # bar[N+L, :] = 1
        return bar
    else:
        raise ValueError("Unknown barrier type")
    

@njit(parallel=True, fastmath=True, cache=True)
def random_walk(N, Ntry, obstacle):
    field = np.zeros((2*N+1, 2*N+1), dtype=np.float64)
    istart, jstart = N, N
    
    # Precompute direction offsets
    di = np.array([1, 0, -1, 0], dtype=np.int32)
    dj = np.array([0, 1, 0, -1], dtype=np.int32)

    for i_try in prange(Ntry):  # Parallel loop
        i = istart
        j = jstart
        
        for j_step in range(N):
            if j_step == N-1:
                field[i, j] += 1  # Corresponds to step N-1
            
            # Keep trying until we find a valid move
            while True:
                direction = np.random.randint(0, 4)  # Faster than random()
                i_trial = i + di[direction]
                j_trial = j + dj[direction]
                
                if obstacle[i_trial, j_trial] == 0:
                    i = i_trial
                    j = j_trial
                    break

        field[i, j] += 1

    field /= Ntry    
    return field

def plot_map(field, N, Ntry, obstacle):
    field = field.copy()  
    field[field == 0] = np.nan
    
    fig, ax = plt.subplots(figsize=(9, 8))
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(f"MC random walk on 2D Cartesian plane, for $N={N}$ and $N-1$")

    bar = plt.imshow(np.log10(field), interpolation="none", cmap="rainbow", 
                     extent=(-N, N, -N, N))
    cbar = plt.colorbar(bar)
    cbar.set_label(r"$\log_{10}(\text{Probability})$")

    # Convert obstacle to float for NaN support
    obstacle_plot = obstacle.astype(np.float64)
    obstacle_plot[obstacle_plot != 0] = 1
    obstacle_plot[obstacle_plot == 0] = np.nan
    plt.imshow(obstacle_plot, interpolation="none", cmap="gray", 
               extent=(-N, N, -N, N))
    

    # Add legend for all elements
    obstacle_patch = plt.Line2D([0], [0], marker='s', color='w', label='Obstacle', 
                                markerfacecolor='black', markersize=10)

    plt.legend(handles=[obstacle_patch], loc='upper right')

    fig.savefig(f"MC_random_walk_N_{N}_with_{Ntry:.2e}_realizations.pdf")
    fig.savefig(f"MC_random_walk_N_{N}_with_{Ntry:.2e}_realizations.png")
    plt.close(fig)

def save_map(field, N, Ntry):
    np.savetxt(f"MC_random_walk_N_{N}_with_{Ntry:.2e}_realizations.txt", field)

def main():
    N = 50
    power = 4
    OBSTACLE = True
    barrier_type = "box"  # "line" or "box" or "double_slit"

    Ntry = 50*int((2*N+1)**power)
    print(f"Start computing for N = {N} for {Ntry:.2e} random walk realizations.")

    if OBSTACLE:
        obstacle = get_barrier(N, barrier_type)
    else:
        obstacle = np.zeros((2*N+1, 2*N+1), dtype=np.int8)


    # First run for numba compilation
    random_walk(N, 1, np.zeros((2*N+1, 2*N+1), dtype=np.int8))

    start = time.time()
    field = random_walk(N, Ntry, obstacle)

    save_map(field, N, Ntry)
    plot_map(field, N, Ntry, obstacle)
    print(f"Successfully finished.\nDuration = {time.time()-start:.3f} s")

if __name__ == "__main__":
    main()