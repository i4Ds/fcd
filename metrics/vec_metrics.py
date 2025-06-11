import numpy as np 
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.spatial import distance

from ..utils.print_utils import d


def get_pred_vis( stx_map, f_matrix, single_vec=True ):
    # Predicted visibilities
    pred_vis = f_matrix@stx_map.flatten() # 48 elements
    if single_vec:
        return pred_vis
    else:
        r_pred_vis = pred_vis[:24] 
        i_pred_vis = pred_vis[24:] 
        return r_pred_vis, i_pred_vis


# ======================================= Chi-Square =======================================

def stx_compute_chi_square( stx_map, f_matrix, vis, sigamp, data_is_real=False ):
    """
    Compute the chi-square value for the given stx_map and f_matrix.

    @stx_map: predicted map
    @f_matrix: Fourier_matrix_STIX
    """
    # Predicted visibilities
    r_pred_vis, i_pred_vis = get_pred_vis( stx_map, f_matrix, single_vec=False )

    # Observed visibilities
    if data_is_real:
        r_vis = np.real(vis)
        i_vis = np.imag(vis)
    else:
        r_vis = vis[:24] 
        i_vis = vis[24:] 
    
    chi_square = ( (r_vis - r_pred_vis)**2 + (i_vis - i_pred_vis)**2 ) / sigamp**2
    chi_square = np.sum( chi_square )
    chi_square /= 23 # 24-1; reduced chi square

    return chi_square # close to 1 ideally.


def chi2_of_vectors( pred_vis, vis, sigamp, data_is_real=False ):
    # Predicted visibilities
    r_pred_vis = pred_vis[:24]
    i_pred_vis = pred_vis[24:]

    # Observed visibilities
    if data_is_real:
        r_vis = np.real(vis)
        i_vis = np.imag(vis)
    else:
        r_vis = vis[:24] 
        i_vis = vis[24:] 
    
    chi_square = ( (r_vis - r_pred_vis)**2 + (i_vis - i_pred_vis)**2 ) / sigamp**2
    chi_square = np.sum( chi_square )
    chi_square /= 23 # 24-1; reduced chi square

    return chi_square # close to 1 ideally.

# ========================================== MSE ===========================================

def mse_of_vectors( y_true, y_pred, print_res=True ):
    mse = mean_squared_error(y_true, y_pred)
    if print_res:
        d(f"MSE: {mse:.2f}")
    return mse

# ========================================== MAE ===========================================

def mae_of_vectors( y_true, y_pred, print_res=True ):
    mae = mean_absolute_error(y_true, y_pred)
    if print_res:
        d(f"MAE: {mae:.2f}")
    return mae

# ================================== Spectral Convergence ==================================

def spectral_convergence( y_true, y_pred, print_res=True ):
    """
    Compute the Spectral Convergence between two Fourier component vectors.

    Parameters:
    y_true (np.array): Ground truth Fourier components.
    y_pred (np.array): Predicted Fourier components by the neural network.

    Returns:
    float: Spectral Convergence score.
    """
    # Compute the difference between the true and predicted spectra
    diff = y_true - y_pred
    
    # Compute the Frobenius norm of the difference
    numerator = np.linalg.norm(diff)
    
    # Compute the Frobenius norm of the true spectrum
    denominator = np.linalg.norm(y_true)
    
    # Avoid division by zero
    if denominator == 0:
        return float('inf')
    
    # Calculate the spectral convergence
    sc = numerator / denominator
    if print_res:
        d(f"Spectral Convergence: {sc:.2f}")
    return sc

# =================================== Cosine Similarity ====================================

def cos_sim_of_vectors( y_true, y_pred, print_res=True ):
    """
    Compute the cosine similarity between two vectors.

    Parameters:
    y_true (np.array): Ground truth vector.
    y_pred (np.array): Predicted vector by the neural network.

    Returns:
    float: Cosine similarity score.

    NP implementation:

    dot_product = np.dot(y_true, y_pred)
    norm_y_true = np.linalg.norm(y_true)
    norm_y_pred = np.linalg.norm(y_pred)
    
    # Avoid division by zero
    if norm_y_true == 0 or norm_y_pred == 0:
        return 0
    
    cos_sim = dot_product / (norm_y_true * norm_y_pred)
    """
    cos_sim = cosine_similarity(y_true.reshape(1, -1), y_pred.reshape(1, -1))[0][0]
    if print_res:
        d(f"Cosine Similarity: {cos_sim:.2f}")
    return cos_sim

# =================================== Vector Metrics ====================================

def euc_of_vectors( y_true, y_pred, print_res=True ):
    """
    Compute the Euclidean distance between two vectors.

    Parameters:
    y_true (np.array): Ground truth vector.
    y_pred (np.array): Predicted vector by the neural network.

    Returns:
    float: Euclidean distance.
    """
    euc = np.linalg.norm(y_true - y_pred)
    if print_res:
        d(f"Euclidean Distance: {euc:.2f}")
        d(f"Euclidean Distance2: {distance.euclidean(y_true, y_pred):.2f}")
    return euc