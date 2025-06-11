import sys
import numpy as np
import pandas as pd
import cv2 as cv
from tqdm import tqdm

from .test_network_utils import get_model, get_custom_model, predict_on_norms
from .network_on_gpu import predict_on_norms_GPU

from ...data.data_utils import to_df_row, combine_npz_data
from ...metrics.img_metrics import ssim_sk, psnr_sk, dice_coeff_np, calc_hd, calc_lap_var
from ...metrics.vec_metrics import *
from ...utils.print_utils import p, p2, d2
from ...utils.pixel_utils import to_grayscale, to_binary, pix_info
from ...utils.plot_utils import plot_box_whisker


def test_sample(org_img, pred_img, print_result=False):
    # Test metrics on grayscale images
    gray_org = to_grayscale(org_img)
    gray_pred = to_grayscale(pred_img)

    ssim_score, _ = ssim_sk( gray_org, gray_pred, print_res=print_result )
    psnr_score = psnr_sk( gray_org, gray_pred, print_res=print_result )
    lap_org, lap_pred = calc_lap_var( gray_org, gray_pred, print_res=print_result )

    # Test metrics on binary images
    bin_org, _ = to_binary( gray_org, use_otsu=True, scale_img=False )
    bin_pred, _ = to_binary( gray_pred, use_otsu=True, scale_img=False )

    hd_score = calc_hd( bin_org, bin_pred, print_res=print_result )
    dice_score = dice_coeff_np( bin_org, bin_pred, print_res=print_result )

    return ssim_score, psnr_score, lap_org, lap_pred, hd_score, dice_score


def test_and_record(model, data, im_key='fwdfit'):
    data_len = len(data)
    ssim_scores = np.empty(data_len)
    dice_scores = np.empty(data_len)
    psnr_scores =  np.empty(data_len)
    lap_scores = np.empty((data_len, 2))
    hd_scores = np.empty(data_len)

    for i in tqdm(range(data_len)):
        predicted_img = predict_on_norms(model, data[i]['vis'])
        
        org_img = data[i][im_key]
        if im_key == 'clean':
            org_img = cv.resize(org_img, (128, 128), interpolation=cv.INTER_AREA)
        
        ssim_score, psnr_score, lap_org, lap_pred, hd_score, dice_score = \
                test_sample(org_img, predicted_img)

        ssim_scores[i] = ssim_score
        dice_scores[i] = dice_score
        psnr_scores[i] = psnr_score
        lap_scores[i] = [lap_org, lap_pred]
        hd_scores[i] = hd_score

    # Extract original and predicted scores
    lap_org = lap_scores[:, 0]
    lap_pred = lap_scores[:, 1]

    # Calculate absolute difference
    # org: np.abs(lap_org - lap_pred)
    diff = lap_org - lap_pred

    # Calculate relative difference
    rel_diff = diff / lap_org

    # Convert to percentage
    percentage_diff = rel_diff * 100

    rows = []
    p(f"{len(data)} data were tested.")
    rows.append(to_df_row('SSIM', ssim_scores))
    rows.append(to_df_row('DICE', dice_scores))
    rows.append(to_df_row('PSNR', psnr_scores))
    rows.append(to_df_row('HD', hd_scores))
    rows.append(to_df_row('Lap_Var', percentage_diff))
    df = pd.DataFrame(rows, columns=['Metric', 'avg(mean)', 'min', 'max', 'med', 'std.var'])
    p(df)

    # build_box_whisker(dice_scores*100, 'Dice Scores')
    # build_box_whisker_df(dice_scores*100, ssim_scores*100, psnr_scores, "Scores")


def calc_chi_square(model, data, f_matrix):
    data_len = len(data['vis'])
    d2("Data samples", data_len)
    chi_predicted = np.empty(data_len)
    chi_mem_ge = np.empty(data_len)
    chi_fwdfit_1 = np.empty(data_len)
    chi_fwdfit_2 = np.empty(data_len)
    chi_clean = np.empty(data_len)

    for i in tqdm(range(data_len)):
        predicted_img = predict_on_norms(model, data['vis'][i])
        chi_predicted[i] = stx_compute_chi_square(predicted_img, f_matrix, data['vis'][i], data['sigamp'][i])
        
        chi_mem_ge[i] = stx_compute_chi_square(data['mem_ge'][i], f_matrix, data['vis'][i], data['sigamp'][i])
        chi_fwdfit_1[i] = stx_compute_chi_square(data['fwdfit_1'][i], f_matrix, data['vis'][i], data['sigamp'][i])
        chi_fwdfit_2[i] = stx_compute_chi_square(data['fwdfit_2'][i], f_matrix, data['vis'][i], data['sigamp'][i])

        clean_img = cv.resize(data['clean_no_res'][i], (128, 128), interpolation=cv.INTER_AREA)
        chi_clean[i] = stx_compute_chi_square(clean_img, f_matrix, data['vis'][i], data['sigamp'][i])

    score_arrays_with_titles = [
        (chi_predicted, 'FCD'),
        (chi_mem_ge, 'MEM_GE'),
        (chi_fwdfit_1, 'FWDFIT_1'),
        (chi_fwdfit_2, 'FWDFIT_2'),
        (chi_clean, 'CLEAN')
    ]
    plot_box_whisker(score_arrays_with_titles, 'Algorithm', 'ChiSquareScore')


def calc_chi_square_labelled(model, data, f_matrix):
    data_len = len(data['vis'])
    d2("Data samples", data_len)
    chi_predicted = np.empty(data_len)
    chi_mem_ge = np.empty(data_len)
    chi_fwdfit = np.empty(data_len)
    chi_clean = np.empty(data_len)

    for i in tqdm(range(data_len)):
        predicted_img = predict_on_norms(model, data['vis'][i])
        chi_predicted[i] = stx_compute_chi_square(predicted_img, f_matrix, data['vis'][i], data['sigamp'][i])
        
        chi_mem_ge[i] = stx_compute_chi_square(data['mem_ge'][i], f_matrix, data['vis'][i], data['sigamp'][i])
        chi_fwdfit[i] = stx_compute_chi_square(data['fwdfit'][i], f_matrix, data['vis'][i], data['sigamp'][i])

        # cc => clean components
        clean_img = cv.resize(data['clean_cc'][i], (128, 128), interpolation=cv.INTER_AREA)
        chi_clean[i] = stx_compute_chi_square(clean_img, f_matrix, data['vis'][i], data['sigamp'][i])

    score_arrays_with_titles = [
        (chi_predicted, 'FCD'),
        (chi_mem_ge, 'MEM_GE'),
        (chi_fwdfit, 'FWDFIT'),
        (chi_clean, 'CLEAN')
    ]
    plot_box_whisker(score_arrays_with_titles, 'Algorithm', 'ChiSquareScore')


def vec_comp_funcs( vis_gt, vis_pr, sigamp ):
    """
    Return all the vector comparison metrics on the given data to be collected and processed.
    @vis_gt: Ground truth visibility
    @vis_pr: Predicted visibility
    @sigamp: Signal amplitude of the @vis_gt
    """
    return mae_of_vectors( vis_gt, vis_pr, False ), \
            cos_sim_of_vectors( vis_gt, vis_pr, False ), \
            spectral_convergence( vis_gt, vis_pr, False ), \
            chi2_of_vectors( vis_pr, vis_gt, sigamp )


def run_vec_metrics(model, data, f_matrix):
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
    clean_images_resized = np.array([cv.resize(img, (128, 128), interpolation=cv.INTER_AREA) for img in data['clean_cc']])
    d2("Clean images resized", clean_images_resized.shape)

    # Bulk predict all the visibility data on network.
    net_predictions = predict_on_norms_GPU(model, data['vis'])

    for i in tqdm(range(data_len)):
        vis_gt = data['vis'][i]
        sigamp = data['sigamp'][i]
        # --- ANN Model --- 
        predicted_img = net_predictions[i]
        metrics_ann[i] = vec_comp_funcs(vis_gt, get_pred_vis(predicted_img, f_matrix), sigamp)
        # --- MEM_GE --- 
        metrics_mem_ge[i] = vec_comp_funcs(vis_gt, get_pred_vis(data['mem_ge'][i], f_matrix), sigamp)
        # --- FWD_FIT ---
        metrics_fwdfit[i] = vec_comp_funcs(vis_gt, get_pred_vis(data['fwdfit'][i], f_matrix), sigamp)
        # --- CLEAN ---
        clean_img = clean_images_resized[i]
        metrics_clean[i] = vec_comp_funcs(vis_gt, get_pred_vis(clean_img, f_matrix), sigamp)

    # Extract the metrics
    # Calculate means
    mean_metrics_ann = np.mean(metrics_ann, axis=0)
    mean_metrics_mem_ge = np.mean(metrics_mem_ge, axis=0)
    mean_metrics_fwdfit = np.mean(metrics_fwdfit, axis=0)
    mean_metrics_clean = np.mean(metrics_clean, axis=0)

    # Calculate medians
    # median_metrics_ann = np.median(metrics_ann, axis=0)
    # median_metrics_mem_ge = np.median(metrics_mem_ge, axis=0)
    # median_metrics_fwdfit = np.median(metrics_fwdfit, axis=0)
    # median_metrics_clean = np.median(metrics_clean, axis=0)

    # Calculate standard deviations
    std_dev_metrics_ann = np.std(metrics_ann, axis=0)
    std_dev_metrics_mem_ge = np.std(metrics_mem_ge, axis=0)
    std_dev_metrics_fwdfit = np.std(metrics_fwdfit, axis=0)
    std_dev_metrics_clean = np.std(metrics_clean, axis=0)

    # Now, if you need to print or return these values:
    p2("Mean Metrics ANN", mean_metrics_ann)
    # print("Median Metrics ANN:", median_metrics_ann)
    p2("Standard Deviation Metrics ANN", std_dev_metrics_ann)

    print("Mean Metrics MEM_GE:", mean_metrics_mem_ge)
    # # print("Median Metrics MEM_GE:", median_metrics_mem_ge)
    print("Standard Deviation Metrics MEM_GE:", std_dev_metrics_mem_ge)

    print("Mean Metrics FWD_FIT:", mean_metrics_fwdfit)
    # # print("Median Metrics FWD_FIT:", median_metrics_fwdfit)
    print("Standard Deviation Metrics FWD_FIT:", std_dev_metrics_fwdfit)

    print("Mean Metrics CLEAN:", mean_metrics_clean)
    # # print("Median Metrics CLEAN:", median_metrics_clean)
    print("Standard Deviation Metrics CLEAN:", std_dev_metrics_clean)


def run_p_vec_metrics(model, data, f_matrix, pv_mem_ge, pv_fwdfit, pv_clean):
    """
    Run all the vector comparison metrics on the given data.
    """
    data_len = len(data['vis'])
    d2("Data samples", data_len)

    # Pre-allocate arrays for metric storage.
    # metrics_ann = np.zeros((data_len, 4))  # four metrics are returned.
    # metrics_mem_ge = np.zeros((data_len, 4))
    # metrics_fwdfit = np.zeros((data_len, 4))
    metrics_clean = np.zeros((data_len, 4))

    # Bulk predict all the visibility data on network.
    net_predictions = predict_on_norms_GPU(model, data['vis'])

    for i in tqdm(range(data_len)):
        vis_gt = data['vis'][i]
        sigamp = data['sigamp'][i]
        # --- ANN Model --- 
        # predicted_img = net_predictions[i]
        # metrics_ann[i] = vec_comp_funcs(vis_gt, get_pred_vis(predicted_img, f_matrix), sigamp)
        # # --- MEM_GE --- 
        # metrics_mem_ge[i] = vec_comp_funcs(vis_gt, pv_mem_ge[i], sigamp)
        # # --- FWD_FIT ---
        # metrics_fwdfit[i] = vec_comp_funcs(vis_gt, pv_fwdfit[i], sigamp)
        # --- CLEAN ---
        # metrics_clean[i] = vec_comp_funcs(vis_gt, pv_clean[i], sigamp)
        clean_img = pv_clean[i]
        metrics_clean[i] = vec_comp_funcs(vis_gt, get_pred_vis(clean_img, f_matrix), sigamp)

    # Extract the metrics
    # Calculate means
    # mean_metrics_ann = np.mean(metrics_ann, axis=0)
    # mean_metrics_mem_ge = np.mean(metrics_mem_ge, axis=0)
    # mean_metrics_fwdfit = np.mean(metrics_fwdfit, axis=0)
    mean_metrics_clean = np.mean(metrics_clean, axis=0)

    # Calculate standard deviations
    # std_dev_metrics_ann = np.std(metrics_ann, axis=0)
    # std_dev_metrics_mem_ge = np.std(metrics_mem_ge, axis=0)
    # std_dev_metrics_fwdfit = np.std(metrics_fwdfit, axis=0)
    std_dev_metrics_clean = np.std(metrics_clean, axis=0)

    # p2("Mean Metrics ANN", mean_metrics_ann)
    # p2("Standard Deviation Metrics ANN", std_dev_metrics_ann)

    # print("Mean Metrics MEM_GE:", mean_metrics_mem_ge)
    # print("Standard Deviation Metrics MEM_GE:", std_dev_metrics_mem_ge)

    # print("Mean Metrics FWD_FIT:", mean_metrics_fwdfit)
    # print("Standard Deviation Metrics FWD_FIT:", std_dev_metrics_fwdfit)

    print("Mean Metrics CLEAN:", mean_metrics_clean)
    print("Standard Deviation Metrics CLEAN:", std_dev_metrics_clean)
        

if __name__ == "__main__":
    f_matrix =np.load(sys.argv[1])
    model = get_custom_model(sys.argv[2])

    # data = combine_npz_data(np.load(sys.argv[3]), np.load(sys.argv[4]), np.load(sys.argv[5]), np.load(sys.argv[6])) # combine_npz_data(data_1, data_2, data_3, data_4)   
    data = np.load(sys.argv[3])
    pv_mem_ge = np.load(sys.argv[4])['arr_0']
    pv_fwdfit = np.load(sys.argv[5])['arr_0']
    # pv_clean = np.load(sys.argv[6])['arr_0']

    clean_maps = np.transpose(data['clean_cc_maps'], (2, 0, 1))
    clean_maps = np.array([cv.resize(img, (128, 128), interpolation=cv.INTER_AREA) for img in clean_maps])
    d2("Clean images resized", clean_maps.shape)

    # calc_chi_square(model, data, f_matrix)
    # calc_chi_square_labelled(model, data, f_matrix)
    run_p_vec_metrics(model, data, f_matrix, pv_mem_ge, pv_fwdfit, clean_maps)

