import sys
import numpy as np
import pandas as pd
import time
import cv2 as cv
from numerize import numerize as nrz
from tqdm import tqdm

import concurrent.futures

from ...metrics.img_metrics import ssim_sk, psnr_sk, calc_hd, dice_coeff_np
from ...metrics.vec_metrics import *
from ...utils.pixel_utils import to_binary, to_grayscale
from ...utils.print_utils import p, d, d2

from .network_on_gpu import predict_on_norms_GPU
from .test_real_data import vec_comp_funcs
from .test_network_utils import get_data, get_model, get_custom_model, predict_bulk, predict_bulk_on_norms, predict_on_norms
from ...data.data_utils import to_df_row


def process_image_pair(images):
    gt, img_map = images  # Unpack the tuple

    # Convert images to grayscale
    gray_org = to_grayscale(gt)
    gray_map = to_grayscale(img_map)

    # Calculate SSIM and PSNR
    d_tiny_range = gt.max() - gt.min()
    ssim_score, _ = ssim_sk(gt, img_map, d_range=d_tiny_range, print_res=False)
    psnr_value = psnr_sk(gt, img_map, d_range=d_tiny_range, print_res=False)

    # Convert grayscale images to binary
    bin_org, _ = to_binary(gray_org, use_otsu=True, scale_img=False)
    bin_map, _ = to_binary(gray_map, use_otsu=True, scale_img=False)

    # Calculate Hausdorff distance and Dice coefficient
    hd_value = calc_hd(bin_org, bin_map, print_res=False)
    dice_value = dice_coeff_np(bin_org, bin_map, print_res=False)

    return ssim_score, psnr_value, hd_value, dice_value


def main(gt_images, map_images):
    image_pairs = list(zip(gt_images, map_images))
    
    diff_ssims = []
    psnr_values = []
    hd_values = []
    dice_values = []

    # Start timing
    start_time = time.time()

    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(process_image_pair, pair) for pair in image_pairs]
        for future in concurrent.futures.as_completed(futures):
            diff_ssim, psnr_value, hd_value, dice_value = future.result()
            diff_ssims.append(diff_ssim)
            psnr_values.append(psnr_value)
            hd_values.append(hd_value)
            dice_values.append(dice_value)

    # End timing
    end_time = time.time()
    execution_time = end_time - start_time
    d(f"Parallel processing time: {execution_time:.2f} seconds")

    # Calculate the mean of the metrics
    rows = []
    p(f"{nrz.numerize(len(gt_images))} data samples were tested.")
    rows.append(to_df_row('SSIM', np.array(diff_ssims)))
    rows.append(to_df_row('DICE', np.array(dice_values)))
    rows.append(to_df_row('PSNR', np.array(psnr_values)))
    rows.append(to_df_row('HD', np.array(hd_values)))
    df = pd.DataFrame(rows, columns=['Metric', 'mean', 'std.dev.'])
    p(df)


def run_vec_metrics(model, data, alg, f_matrix):
    """
    Run all the vector comparison metrics on the given data.
    """
    data_len = len(data['vis'])
    d2("Data samples", data_len)

    # Pre-allocate arrays for metric storage.
    metrics_ann = np.zeros((data_len, 4))  # four metrics are returned.
    metrics_mem_ge = np.zeros((data_len, 4))
    metrics_fwdfit = np.zeros((data_len, 4))
    metrics_clean = np.zeros((data_len, 4))

    # Resize all clean images.
    clean_images_resized = np.array([cv.resize(img, (128, 128), interpolation=cv.INTER_AREA) for img in alg['clean_sr_all']])
    d2("Clean images resized", clean_images_resized.shape)

    # Bulk predict all the visibility data on network.
    net_predictions = predict_on_norms_GPU(model, data['vis'])

    for i in tqdm(range(1)):
        vis_gt = data['vis'][i]
        sigamp = data['sigamp'][i]
        # --- ANN Model --- 
        predicted_img = net_predictions[i]
        metrics_ann[i] = vec_comp_funcs(vis_gt, get_pred_vis(predicted_img, f_matrix), sigamp)
        # --- MEM_GE --- 
        metrics_mem_ge[i] = vec_comp_funcs(vis_gt, get_pred_vis(alg['mem_ge'][i], f_matrix), sigamp)
        # --- FWD_FIT ---
        metrics_fwdfit[i] = vec_comp_funcs(vis_gt, get_pred_vis(alg['fwdfit'][i], f_matrix), sigamp)
        # --- CLEAN ---
        clean_img = clean_images_resized[i]
        metrics_clean[i] = vec_comp_funcs(vis_gt, get_pred_vis(clean_img, f_matrix), sigamp)

    # Calculate means
    mean_metrics_ann = np.mean(metrics_ann, axis=0)
    mean_metrics_mem_ge = np.mean(metrics_mem_ge, axis=0)
    mean_metrics_fwdfit = np.mean(metrics_fwdfit, axis=0)
    mean_metrics_clean = np.mean(metrics_clean, axis=0)

    # Calculate standard deviations
    std_dev_metrics_ann = np.std(metrics_ann, axis=0)
    std_dev_metrics_mem_ge = np.std(metrics_mem_ge, axis=0)
    std_dev_metrics_fwdfit = np.std(metrics_fwdfit, axis=0)
    std_dev_metrics_clean = np.std(metrics_clean, axis=0)

    # Now, if you need to print or return these values:
    print("Mean Metrics ANN:", mean_metrics_ann)
    print("Standard Deviation Metrics ANN:", std_dev_metrics_ann)
    print("--- * --- * --- * --- * ---")
    print("Mean Metrics MEM_GE:", mean_metrics_mem_ge)
    print("Standard Deviation Metrics MEM_GE:", std_dev_metrics_mem_ge)
    print("--- * --- * --- * --- * ---")
    print("Mean Metrics FWD_FIT:", mean_metrics_fwdfit)
    print("Standard Deviation Metrics FWD_FIT:", std_dev_metrics_fwdfit)
    print("--- * --- * --- * --- * ---")
    print("Mean Metrics CLEAN:", mean_metrics_clean)
    print("Standard Deviation Metrics CLEAN:", std_dev_metrics_clean)


if __name__ == "__main__":
    visibilities, ground_truth = get_data(sys.argv[1]) 

    if len(sys.argv) == 5 and sys.argv[3] == "0":
        key = sys.argv[4]
        predicted_images = np.load(sys.argv[2])[key]
        if "clean" in key:
            predicted_images = np.array([cv.resize(img, (128, 128), interpolation=cv.INTER_AREA) for img in predicted_images])#INTER_AREA
        d(f"{key} images are loaded.")
        main(ground_truth, predicted_images)
    elif sys.argv[3] == "1":
        data = np.load(sys.argv[1])
        alg = np.load(sys.argv[2])
        f_matrix = np.load(sys.argv[4])
        model = get_custom_model(sys.argv[5])

        run_vec_metrics(model, data, alg, f_matrix)
    else:
        if len(sys.argv) > 3:
            model = get_custom_model(sys.argv[2])
        else:
            model = get_model(sys.argv[2])

        '''
        Tests showed that for image comparison, 'prediction on norms' on sim. data is not necessary. However, the test data should be normalised.
        DICE and HD values are the same with or without normalisation.
        SSIM and PSNR values are awkwardly high with normalisation, 98.8 % and 57.4 respectively.

        Still, the code is:
        data = np.load(sys.argv[1])  # Load the data
        visibilities = data["vis"]
        ground_truth = data["gt"]
        alpha_vec = data["alpha"]
        predicted_images = predict_bulk_on_norms(model, visibilities, alpha_vec)
        '''
            
        predicted_images = predict_bulk(model, visibilities)
        d2( "Predictions are ready! Shape", predicted_images.shape )
        main(ground_truth, predicted_images)