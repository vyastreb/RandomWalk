import numpy as np
import matplotlib.pyplot as plt
from numba import njit, prange
from skimage.measure import label
import time
import RandomField as rf

def connectivity_analysis(_indicator):
    binary = _indicator == -1
    n = _indicator.shape[0]
    labels = label(binary, connectivity=1)  # 4-connectivity is faster
    
    # Efficient periodic boundary conditions
    left_boundary = labels[:, 0]
    right_boundary = labels[:, -1]
    
    # Create label mapping for merging
    merge_map = {}
    for i in range(n):
        left_label = left_boundary[i]
        right_label = right_boundary[i] 
        if left_label > 0 and right_label > 0 and left_label != right_label:
            merge_map[right_label] = left_label
    
    # Apply merging (single pass)
    if merge_map:
        for old_label, new_label in merge_map.items():
            labels[labels == old_label] = new_label
    
    # Fast percolation check using sets
    top_labels = set(labels[0, :]) - {0}
    bottom_labels = set(labels[-1, :]) - {0}
    left_labels = set(labels[:, 0]) - {0}
    right_labels = set(labels[:, -1]) - {0}
    
    percolating_labels = top_labels & bottom_labels & left_labels & right_labels
    
    if percolating_labels:
        selected_color = next(iter(percolating_labels))
        _indicator_original = _indicator * (labels == selected_color)
        return _indicator_original
    else:
        print("No percolation detected.")
        return None

# Define barriers/obstacles here
def get_barrier(N):
    Hurst = 0.5
    k_low = 12./N
    k_high = 4*k_low
    z_cut = 0.3

    random_field = rf.periodic_gaussian_random_field(2, N, Hurst, k_low, k_high, False, False)
    mean = np.mean(random_field)
    random_field -= mean
    std = np.std(random_field)
    random_field /= std  # Normalize to unit standard deviation

    # bar = plt.imshow(random_field, cmap='viridis')
    # plt.colorbar(bar)
    # plt.show()

    indicator = random_field.copy()
    indicator[random_field < z_cut] = -1
    indicator[random_field >= z_cut] = 1

    # bar = plt.imshow(indicator, cmap='gray')
    # plt.colorbar(bar)
    # plt.show()

    # Remove isolated islands in the obstacle
    indicator_new = connectivity_analysis(indicator)
    indicator_new[indicator_new == 0] = 1.
    indicator_new[indicator_new < 0] = 0.
    
    fig, ax = plt.subplots()
    # invert the grayscale colormap of the last image and add a colorbar
    bar = plt.imshow(indicator_new, cmap='gray', interpolation='none')
    bar.set_cmap('gray_r')
    plt.colorbar(bar)
    plt.show()
    fig.savefig(f"obstacle_random_field_N_{N}_klow_{k_low:.3f}_khigh_{k_high:.3f}_zcut_{z_cut:.2f}.pdf")


    return indicator_new.astype(np.int8)
    
@njit(parallel=True, fastmath=True, cache=True)
def random_walk(N, Ntry, obstacle, istart, jstart):
    field = np.zeros((N,N), dtype=np.int64)
    
    # Count total accessible points (non-obstacle points)
    total_accessible = 0
    for i in prange(N):
        for j in prange(N):
            if obstacle[i, j] == 0:
                total_accessible += 1
    
    # Track visited points
    visited = np.zeros((N, N), dtype=np.int8)
    visited[istart, jstart] = 1
    visited_count = 1
    
    # Precompute direction offsets
    di = np.array([1, 0, -1, 0], dtype=np.int8)
    dj = np.array([0, 1, 0, -1], dtype=np.int8)

    iteration = 0
    i, j = istart, jstart
    while True:        
        while True:
            direction = np.random.randint(0, 4) 
            i_trial = (i + di[direction]) % N
            j_trial = (j + dj[direction]) % N

            if obstacle[i_trial, j_trial] == 0:
                i = i_trial
                j = j_trial
                break
        
        field[i, j] += 1
        
        # Check if this is a new visited point
        if visited[i, j] == 0:
            visited[i, j] = 1
            visited_count += 1
            
            # Stop if all accessible points have been visited
            if visited_count == total_accessible:
                break
        
        iteration += 1

        # if iteration == Ntry:
        #     break

    return field, iteration

def plot_map(field, N, Ntry, obstacle, istart, jstart, prefix=""):
    field = field.copy()  
    # field[field == 0] = np.nan
    power_field = 2.

    fig, ax = plt.subplots(figsize=(9, 8))
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(f"MC random walk with obstacles, for $N={N}$")

    bar = plt.imshow(field**power_field, interpolation="none", cmap="rainbow", 
                     extent=(0, N, 0, N))
    # bar = plt.imshow(np.log10(field), interpolation="none", cmap="rainbow", 
    #                  extent=(0, N, 0, N))
    cbar = plt.colorbar(bar)
    cbar.set_label(fr"$(\text{{Normalized number of visits}})^{{{power_field:.2f}}}$")

    # Convert obstacle to float for NaN support
    obstacle_plot = obstacle.astype(np.float64)
    obstacle_plot[obstacle_plot != 0] = 1
    obstacle_plot[obstacle_plot == 0] = np.nan
    plt.imshow(obstacle_plot, interpolation="none", cmap="gray", 
               extent=(0, N, 0, N))
    

    # Add legend for all elements
    obstacle_patch = plt.Line2D([0], [0], marker='s', color='w', label='Obstacle', 
                                markerfacecolor='black', markersize=10)
    
    # Add a red star at the starting point
    plt.plot(jstart, istart, marker='*', markerfacecolor='white', markeredgecolor='k', markersize=15, label='Start', alpha=0.5)
    
    plt.legend(loc='upper right')

    fig.savefig(f"MC_random_walk_with_random_obstacles_N_{N}_{prefix}.pdf")
    fig.savefig(f"MC_random_walk_with_random_obstacles_N_{N}_{prefix}.png", dpi=300)
    plt.close(fig)

def save_map(field, N, Ntry):
    np.savetxt(f"MC_random_walk_N_{N}_with_{Ntry:.2e}_realizations.txt", field)

def main():
    N = 500
    Ntry = 1e7
    OBSTACLE = True
    barrier_type = "box"  # "line" or "box" or "double_slit"

    if OBSTACLE:
        obstacle = get_barrier(N)
    else:
        obstacle = np.zeros((N,N), dtype=np.int16)

    istart, jstart = N//2, N//2
    while True:
        if obstacle[istart, jstart] == 0:
            break
        jstart += 1
        if jstart >= N:
            jstart = 0

    # exit(1)
    # First run for numba compilation
    random_walk(N, 1, obstacle, istart, jstart)


    field, steps = random_walk(N, Ntry, obstacle, istart, jstart)
    field_float = field / float(steps)
    plot_map(field_float, N, Ntry, obstacle, istart, jstart, "single_run")

    for i in range(10):
        _field, steps = random_walk(N, Ntry, obstacle, istart, jstart)
        _field_float = _field / float(steps)
        field_float += _field_float
        print("Run 10: i =", i)
    plot_map(field_float, N, Ntry, obstacle, istart, jstart, "10_runs")

    for i in range(100):
        _field, steps = random_walk(N, Ntry, obstacle, istart, jstart)
        _field_float = _field / float(steps)
        field_float += _field_float
        print("Run 100: i =", i)
    plot_map(field_float, N, Ntry, obstacle, istart, jstart, "100_runs")

    # # save_map(field, N, Ntry)
    # plot_map(field, N, Ntry, obstacle, start_i, start_j)
    # print(f"Successfully finished.\nDuration = {time.time()-start:.3f} s")

if __name__ == "__main__":
    main()