# ===================================== System Imports =====================================
import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # FATAL

import sys
import platform

# ======================================= TF- Imports ======================================
import tensorflow as tf

from tensorflow.keras import callbacks
from tensorflow.keras import losses

from .models_tf import *
from .epoch_dots import EpochDots
from ...metrics.ml_tf import bin_dice_co, bce_mse_loss, bce_mae_loss, ssim, mse_loss

# ===================================== WandB Imports ======================================
import wandb
from wandb.keras import WandbMetricsLogger, WandbCallback, WandbEvalCallback
from .wandb_image import WandbImageLogger

# ====================================== Other Imports =====================================
from ...data.data_loader import get_npz_data
from ...data.data_utils import generate_sample
from ...utils.print_utils import d, e, f
import numpy as np

# ==========================================================================================
# ======================================= Functions ========================================
# ==========================================================================================


# -------------------------------------- Handle GPUs ---------------------------------------
def tf_gpu_settings():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            # Currently, memory growth needs to be the same across GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
                logical_gpus = tf.config.list_logical_devices("GPU")
                d(f"{len(gpus)} Physical GPUs, {len(logical_gpus)} Logical GPUs")
        except RuntimeError as error:
            # Memory growth must be set before GPUs have been initialized
            e(error)
    else:
        f('No GPU available, aborting...')


# ------------------------------------------------------------------------------------------
# ----------------------------- Optimiser and Custom Callbacks -----------------------------
# ------------------------------------------------------------------------------------------

"""
STEPS_PER_EPOCH = N_TRAIN//BATCH_SIZE -> Set to 200K//64 by default.
"""
def get_optimiser(set_lr=True, tr_set_size=200000, batch_size=64):
    if platform.system() == "Darwin" and platform.processor() == "arm":
        Opt = tf.keras.optimizers.legacy.Adam
    else:
        Opt = tf.keras.optimizers.Adam
    
    if set_lr:
        steps_per_epoch=tr_set_size//batch_size
        lr_schedule = tf.keras.optimizers.schedules.InverseTimeDecay(
                            0.001,
                            decay_steps=steps_per_epoch*1000,
                            decay_rate=1,
                            staircase=False)
        return Opt(lr_schedule,
                #    weight_decay=0.01
                #    momentum=0.9
                   )
    else:
        return Opt()
    

def get_callbacks(val_in, val_out):
    return [
        EpochDots(report_every=5),
        callbacks.EarlyStopping(
            monitor="val_loss", mode="min", patience=10, verbose=1, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-6),
        # WandbMetricsLogger(log_freq="epoch"),
        # WandbImageLogger(val_in, val_out, frequency=5),
    ]

# ------------------------------------------------------------------------------------------
# -------------------------------------- Train Model ---------------------------------------
# ------------------------------------------------------------------------------------------

def train_model(tr_data_path, val_data_path=None, save_model=False):
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Get Training Data ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    tr_vis, tr_img = get_npz_data(tr_data_path, x_key='vis', y_key='gt')
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Get Model ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    model = up_ae_gaus()
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Compile Model ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    model.compile(
        get_optimiser(False, tr_set_size=len(tr_vis), batch_size=128), 
        loss=bce_mae_loss,
        metrics=[bin_dice_co] 
    )
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Summerise Model ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    model.summary()
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~ Get Data for Visual Validation ~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if val_data_path is not None:
        val_vis, val_img = get_npz_data(val_data_path, x_key='vis', y_key='gt')
    else:
        val_vis, val_img = generate_sample(tr_vis, tr_img)
         # Small data alert!
        # val_vis = tr_vis[-200:]
        # val_img = tr_img[-200:]
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Train ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    history = model.fit(
        tr_vis,#[:1000],
        tr_img,#[:1000],
        batch_size=128,
        shuffle=True,
        epochs=1000,
        # validation_split=0.2,
        validation_data=(val_vis, val_img),
        # 0 = silent, 1 = progress bar, 2 = one line per epoch; Use 0 with EpochDots.
        verbose=0,
        callbacks=get_callbacks(val_vis, val_img),
    )
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ Save ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    if save_model:
        model_name = 'fcd'
        if tf_version < 12:
            model.save(model_name+'.h5')
        else:
            model.save(model_name+'.keras')

        np.savez("fcd.npz", history)


# ==========================================================================================
# ========================================== MAIN ==========================================
# ==========================================================================================
if __name__ == "__main__":
    tf_version = int(tf.__version__.split('.')[1])

    if tf_version >= 15 and \
            not (platform.system() == "Darwin" and platform.processor() == "arm"):
       tf_gpu_settings()
    
    train_model(sys.argv[1], 
                None if len(sys.argv) <=2 else sys.argv[2], 
                save_model=True)
