import sys
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
from skimage.filters import threshold_multiotsu

from .print_utils import p2, p


def pix_info( img, open_img=False, img_path="" ):
    if open_img:
        img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
    
    p( '-------- PIX Info. --------')
    p2( 'Type', img.dtype )
    p2( 'Shape', img.shape )
    p( f'Pixel values -> min: {img.min():.2f}, max: {img.max():.2f}, mean: {img.mean():.2f}, std-dev: {img.std():.2f}' )


def to_grayscale( img, max_pix_val=255 ):
    alpha = max_pix_val/img.max()
    return (img * alpha).astype(np.uint8)


def to_binary( img, use_otsu=True, scale_img=False, threshold=None ):
    '''
    I previously used below line for global-thresholding:
        _, im1_bin = cv.threshold(img, threshold, 1.0, cv.THRESH_BINARY)
    '''
    if use_otsu:
        if scale_img:
            # Convert image into grayscale.
            img = to_grayscale(img)
        
        thresholds = threshold_multiotsu(img)
        # I only need the first threshold.
        threshold = thresholds[0]
        
    elif threshold is None:
        threshold = img.mean()
        thresholds = [threshold]
        
    return (img > threshold).astype(np.uint8), thresholds


def save_images( images, path, prefix='img', ext='png' ):
    """
    Save all images in the list to the specified path.
    This function is written especially for the LPIPS experiments.
    """
    for i, img in enumerate(images):
        img_file = f'{path}/{prefix}/{i}.{ext}'
        plt.imsave(img_file, img, cmap='gray')
    p2( 'All images are saved at', path+prefix )



if __name__ == "__main__":
    p("Loading data...")
    data = np.load(sys.argv[1])
    path = sys.argv[2]
    pr = sys.argv[3]
    img_data = data[pr]
    p(f"Saving {pr} images...")
    save_images(img_data, path, prefix=pr)
    p("Done!")