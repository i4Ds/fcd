import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # FATAL
import tensorflow as tf

# ================================== TF Loss and Metrics ===================================


def ssim(y_true, y_pred):
    return tf.reduce_mean(tf.image.ssim(y_true, y_pred, 1.0))


def psnr(y_true, y_pred):
    return tf.reduce_mean(tf.image.psnr(y_true, y_pred, 1.0))


def psnr_loss(y_true, y_pred):
    loss = 1 - psnr(y_true, y_pred)
    return loss


def p_bce_loss(y_true, y_pred):
    """
    Pixel-wise Binary Cross-Entropy Loss
    """
    # Flatten the tensors to shape [batch_size * num_pixels]
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])

    # Compute binary cross-entropy loss
    loss = tf.keras.losses.binary_crossentropy(y_true_flat, y_pred_flat)
    return loss


def bce_mse_loss(y_true, y_pred):
    bce_loss = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    mse_loss = tf.keras.losses.mean_squared_error(y_true, y_pred)
    return (bce_loss+mse_loss)*1000


def bce_mae_loss(y_true, y_pred):
    bce_loss = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    mae_loss = tf.keras.losses.mean_absolute_error(y_true, y_pred)
    return (bce_loss+mae_loss)*1000


def mse_loss(y_true, y_pred):
    return tf.keras.losses.mean_squared_error(y_true, y_pred)*(10**8)


def pearson_correlation_coefficient(y_true, y_pred):
    """
    Pearson Correlation Coefficient as a Keras metric.
    """
    x = y_true
    y = y_pred
    mx = tf.reduce_mean(x)
    my = tf.reduce_mean(y)
    xm, ym = x - mx, y - my
    r_num = tf.reduce_sum(tf.multiply(xm, ym))
    r_den = tf.sqrt(
        tf.multiply(tf.reduce_sum(tf.square(xm)), tf.reduce_sum(tf.square(ym)))
    )
    r = r_num / r_den

    r = tf.maximum(tf.minimum(r, 1.0), -1.0)
    return r


def dice_coefficient(y_true, y_pred, epsilon=1e-7):
    """
    Dice Coefficient metric for evaluating the similarity between two images.
    Dice = 2 |A∩B| / (|A|+|B|) = 2 TP / (2 TP + FP + FN)
    """
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])

    intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
    union = tf.reduce_sum(y_true_flat + y_pred_flat)

    dice = 2.0 * (intersection + epsilon) / (union + epsilon)
    return dice


def dice_loss(y_true, y_pred):
    loss = 1 - dice_coefficient(y_true, y_pred)
    return loss


def binarise_images(y_true, y_pred, threshold=0.5):
    return tf.cast(
        tf.greater_equal(y_true, tf.reduce_mean(y_true)), tf.float32
    ), tf.cast(tf.greater_equal(y_pred, tf.reduce_mean(y_pred)), tf.float32)


def combined_dice_bce_loss(y_true, y_pred, alpha=0.5, beta=0.5):
    # Dynamically compute the threshold based on the mean of y_true
    threshold = tf.reduce_mean(y_true)

    # Binarise predictions based on the threshold
    y_true_bin, y_pred_bin = binarise_images(y_true, y_pred, threshold)

    # Calculate Binary Cross-Entropy Loss
    bce = p_bce_loss(y_true_bin, y_pred_bin)

    # Calculate Dice Loss
    dl = dice_loss(y_true_bin, y_pred_bin)

    # Combine the losses
    combined_loss = alpha * bce + beta * dl
    return combined_loss


def bin_dice_co(y_true, y_pred):
    y_true_bin, y_pred_bin = binarise_images(y_true, y_pred)
    return dice_coefficient(y_true_bin, y_pred_bin)
