import cv2 as cv
import numpy as np

# to calculate SSIM
from skimage.metrics import structural_similarity

# to calculate PSNR
from skimage.metrics import peak_signal_noise_ratio

# The Hausdorff Distance
from skimage.metrics import hausdorff_distance

from ..utils.print_utils import d


# ================================== Numpy based Metrics ===================================


def dice_coeff_np(im1_bin, im2_bin, epsilon=1e-7, print_res=True):
    y_true_flat = im1_bin.flatten()
    y_pred_flat = im2_bin.flatten()
    
    intersection = np.sum(y_true_flat * y_pred_flat)
    union = np.sum(y_true_flat) + np.sum(y_pred_flat)
    dice = 2.0 * (intersection + epsilon) / (union + epsilon)
    
    if print_res:
        d(f"Dice: % {dice*100:.2f}")
        
    return dice


# ==================================== SKImage Metrics =====================================


def psnr_sk(org_img, pred_img, d_range=255, print_res=True):
    psnr_res = peak_signal_noise_ratio(
        image_true=org_img,
        image_test=pred_img,
        data_range=d_range,
    )
    
    if print_res:
        d(f"PSNR: {psnr_res:.2f}")
        
    return psnr_res


def ssim_sk(im1, im2, d_range=255., print_res=True):
    # below parameters match the work of Wang et al. (2004)
    score, diff = structural_similarity(
        im1,
        im2,
        data_range=d_range,
        full=True,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    
    if print_res:
        d(f"SSIM: % {score*100:.2f}")
        
    return score, diff


def calc_hd(im1_bin, im2_bin, print_res=True):
    hdd = hausdorff_distance(im1_bin, im2_bin, method="standard")
    
    if print_res:
        d(f"HDD: {hdd:.2f}")
        
    return hdd


def calc_lap_var(im1, im2, print_res=True):
    # Laplacian variance
    lap1 = cv.Laplacian(im1, cv.CV_64F).var()
    lap2 = cv.Laplacian(im2, cv.CV_64F).var()
    
    if print_res:
        d(f"Laplacian Variance: 1){lap1:.5f}, 2){lap2:.5f}")
        
    return lap1, lap2