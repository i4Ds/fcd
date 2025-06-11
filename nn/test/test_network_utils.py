import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # FATAL
import tensorflow as tf

import sys
import numpy as np
import pickle

import matplotlib.pyplot as plt
import cv2 as cv

# load tf model
from tensorflow.keras.saving import load_model
from ...metrics.img_metrics import ssim_sk, psnr_sk, calc_hd, calc_lap_var, dice_coeff_np
from ...data.data_loader import get_npz_data
from ...data.data_utils import get_alpha
from ...utils.print_utils import p, d2
from ...utils.pixel_utils import to_binary, to_grayscale, pix_info
from ..train.filters import GaussianFilter



def get_custom_model(model_path):
    '''
    Custom object load example:
    model = load_model('path/to/model.h5', custom_objects={'SelfAttention': SelfAttention})
    custom_objects={'ssim': ssim, 
                    'psnr': psnr, 
                    'bin_dice_co': bin_dice_co,
                    'p_bce_loss': p_bce_loss}
    '''
    p(f"Loading custom model ({model_path})...")
    model = load_model(model_path,
                       custom_objects={'GaussianFilter': GaussianFilter},
                       compile=False)
    p("Done!")
    return model


def get_model(model_path):
    p("Loading model...")
    model = load_model(model_path,
                       compile=False)
    p("Done!")
    return model


def get_data(data_path, data_key='gt'):
    test_vis, test_img = get_npz_data(data_path, x_key='vis', y_key=data_key)
    return test_vis, test_img


def load_pickle_data(in_file):
    p("Loading pickled data...")
    with open(in_file, 'rb') as f:
        data = pickle.load(f)
    p("Done!")
    return data


def evaluate_model(model, test_vis, test_img):
    p("Evaluating model...")
    model.evaluate(test_vis, test_img)
    p("Done!")


def predict_bulk( model, norm_vis_arr ):
    predictions = model.predict( norm_vis_arr, batch_size=1000 )
    return np.squeeze(predictions)


def predict_on_norms( model, vis, print_pred=False ):
    alpha = get_alpha( vis, pix_size=2.0 )
    norm_vis = vis/alpha
    predicted_img = model.predict( np.expand_dims(norm_vis, axis=0), verbose=print_pred )
    predicted_img = np.squeeze( predicted_img )
    return predicted_img * alpha


def predict_bulk_on_norms( model, norm_vis_arr, alpha_arr ):
    predictions = model.predict( norm_vis_arr, batch_size=1000 )
    '''
    Another way for alpha_arr:
        alpha_arr = np.expand_dims( alpha_arr, axis=1 )
        alpha_arr = np.repeat( alpha_arr, 128*128, axis=1 )
        alpha_arr = np.reshape( alpha_arr, ( 40000, 128, 128 ) )
    '''
    n_predictions = predictions * alpha_arr[:, np.newaxis, np.newaxis, np.newaxis]
    return np.squeeze(n_predictions)
    

def predict_img( model, vis, print_pred=False ):
    predicted_img = model.predict( np.expand_dims(vis, axis=0), verbose=print_pred )
    predicted_img = np.squeeze( predicted_img )
    return predicted_img


"""
This function will predict(reconstruct) and save images in the specified directories.

Example usage:
predict_and_save(model, test_vis[38000:38002], test_img[38000:38002])

Example call from terminal:
python -m fcd.nn.test.test_network_utils fcd.keras test_data.npz
"""
def predict_and_save(model, test_vis, test_img):
    # Define your paths for predicted and original images
    pred_img_path = 'out_img/prd_1k' #prd_img
    if not os.path.exists(pred_img_path):
        os.makedirs(pred_img_path)

    org_img_path = 'out_img/gt_1k' #org_img
    if not os.path.exists(org_img_path):
        os.makedirs(org_img_path)

    for idx in range(len(test_img)): 
        im1 = predict_img(model, test_vis[idx])  # Predicted image
        im2 = test_img[idx]  # Original image
        
        # Save predicted image
        pred_img_file = os.path.join(pred_img_path, f'{idx}.png')
        plt.imsave(pred_img_file, im1, cmap='gray')  # Adjust cmap as per your image type
        
        # Save original image
        org_img_file = os.path.join(org_img_path, f'{idx}.png')
        plt.imsave(org_img_file, im2, cmap='gray')  # Adjust cmap as per your image type
        
    p("Images have been saved.")

'''
This function will read and test the predicted images against the original images.

Example usage:
read_and_test('out_img/org_img', 'out_img/prd_img', limit=2)

Example call from terminal:
python -m fcd.nn.test.test_network_utils
'''
def read_and_test(path_ref, path_prd, limit=5):
    files = os.listdir(path_ref)
    for file in files[:limit]:
        if os.path.exists(os.path.join(path_prd, file)):
            p(f"Testing {file}...")
            # Read images
            ref_img = cv.imread(os.path.join(path_ref, file), cv.IMREAD_GRAYSCALE)
            prd_img = cv.imread(os.path.join(path_prd, file), cv.IMREAD_GRAYSCALE)

            # pix_info(ref_img)
            # pix_info(prd_img)

            # Test metrics on grayscale images
            ssim_sk(ref_img, prd_img)
            psnr_sk(ref_img, prd_img)
            calc_lap_var(ref_img, prd_img)
            # Test metrics on binary images
            bin_ref, _ = to_binary(ref_img, use_otsu=True, scale_img=False)
            bin_prd, _ = to_binary(prd_img, use_otsu=True, scale_img=False)
            dice_coeff_np(bin_ref, bin_prd)
            calc_hd(bin_ref, bin_prd)


if __name__ == "__main__":
    model = get_custom_model(sys.argv[1])
    test_vis, test_img = get_data(sys.argv[2], 
                                  sys.argv[3] if len(sys.argv) > 3 else 'gt')
    predict_and_save(model, test_vis, test_img)







