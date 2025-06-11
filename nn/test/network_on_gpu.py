'''
How to run this script:
* on non-(NVIDIA)GPU machines:
export NUMBA_ENABLE_CUDASIM=1

python3 -m fcd.nn.test.network_on_gpu fcd.keras test_data.npz 10 1000 0
'''

import warnings
from numba import NumbaPerformanceWarning
warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)

from numba import cuda

import math
import numpy as np
import sys
import time
import pandas as pd

from .test_network_utils import get_custom_model
from ...utils.print_utils import t0, p2, d
from ...utils.plot_utils import plot_maps
from ...data.data_utils import to_df_row

ON_CPU = True


@cuda.jit
def calc_alphas_cpu(vis_arrays, alphas, norm_vis):
    pos = cuda.grid(1)
    if pos < alphas.size:
        nvis = np.sqrt(
            np.square(vis_arrays[pos, :24]) + np.square(vis_arrays[pos, 24:]))
        alphas[pos] = np.max(nvis) * 0.5
        for i in range(vis_arrays.shape[1]):
            norm_vis[pos][i] = vis_arrays[pos][i] / alphas[pos]


@cuda.jit
def calc_alphas_gpu(vis_arrays, alphas, norm_vis):
    pos = cuda.grid(1)
    if pos < alphas.size:
        nvis = cuda.shared.array(shape=(24), dtype=np.float32)
        for i in range(nvis.size):
            first = vis_arrays[pos, i] * vis_arrays[pos, i]
            second = vis_arrays[pos, 24+i] * vis_arrays[pos, 24+i]
            nvis[i] = math.sqrt(first + second)
        alphas[pos] = max(nvis) * 0.5
        for i in range(vis_arrays.shape[1]):
            norm_vis[pos][i] = vis_arrays[pos][i] / alphas[pos]


def predict_on_norms_GPU(model, vis):
    print(vis)
    print(vis.shape)
    print(vis.shape[0])
    norm_vis = np.empty(vis.shape)
    alphas = np.empty(vis.shape[0], dtype=np.float32)

    threadsperblock = 32
    blockspergrid = (alphas.size + (threadsperblock - 1)) // threadsperblock

    if ON_CPU:
        calc_alphas_cpu[blockspergrid, threadsperblock](vis, alphas, norm_vis)
    else:
        calc_alphas_gpu[blockspergrid, threadsperblock](vis, alphas, norm_vis)

    predicted_img = model.predict(norm_vis, batch_size=128, verbose=False)
    predicted_img = predicted_img * alphas[:, np.newaxis, np.newaxis, np.newaxis]
    norm_out = np.squeeze(predicted_img)

    return norm_out


def run_vis(model, vis):
    start_time = time.time()
    out_data = predict_on_norms_GPU(model, vis)
    end_time = time.time()
    execution_time = end_time - start_time
    # d(f"Vis_size: {vis.shape}, Processing time: {execution_time:.2f} seconds")

    # plot_maps(
    #     out_data[1914:1918], 
    #     np.arange(4),
    #     np.repeat('turbo', 4),
    # )
    return execution_time


if __name__ == "__main__":
    model = get_custom_model(sys.argv[1])
    data = np.load(sys.argv[2])
    # how many times to run the model
    runtime = int(sys.argv[3])
    # how many data points to use
    data_count = int(sys.argv[4])
    # start index
    st_idx = int(sys.argv[5])
    # ================================================================================
    vis = data["vis"]
    p2("Data is loaded! Size", vis.shape)

    # Examples:
    # run_vis(model, vis[np.random.randint(0, len(vis), 1)])
    # run_vis(model, vis[:100])

    runtime_arr = np.empty(runtime)

    for i in range(runtime):
        runtime_arr[i] = run_vis(model, vis[np.random.randint(0, len(vis), data_count)])

    rows = []
    rows.append(to_df_row(f'Runtime-{data_count}', runtime_arr[st_idx:]))
    df = pd.DataFrame(rows, columns=['Runtime', 'mean', 'std.dev.'])
    t0(df)
    